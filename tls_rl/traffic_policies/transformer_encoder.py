import torch
import torch.nn as nn
import torch.nn.functional as F
import os
from typing import Tuple
try:
    from traffic_policies.raw_traffic_utils import process_raw_traffic
except ImportError:
    import sys
    sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
    from traffic_policies.raw_traffic_utils import process_raw_traffic
from typing import Dict


class RawTrafficEncoder(nn.Module):
    """
    This is an Transformer-based encoder that takes raw traffic data (e.g., position and angle of vehicles) as input.
    If raw_traffic is None, then volume_tl_index must not be None, and only the volume_tl_index (and the cls token) are used.
    """
    def __init__(self, 
                 observation_information: dict,
                 tokenizer_information: dict,
                 embed_dim: int = 64, 
                 num_encoder_layers: int = 2, 
                 num_heads: int = 4, 
                 dropout: float = 0.1, 
                 encoder_output: str = "cls", 
                 add_type_embedding: bool = True, 
                 apply_masking: bool = True):
        super(RawTrafficEncoder, self).__init__()
        self.encoder_output = encoder_output
        self.apply_masking = apply_masking
        assert encoder_output in ["cls", "full", "current_action"], "encoder_output should be either 'cls', 'full' or 'current_action'"
        assert all(key in tokenizer_information for key in observation_information), "All keys in tokenizer_information must be in observation_information"

        if add_type_embedding:
            self.type_embedding = nn.Parameter(torch.randn(len(list(observation_information.keys()))+1, 1, embed_dim))
        self.add_type_embedding = add_type_embedding

        self.tokenizers = nn.ModuleDict()
        for feature, features_dim in observation_information.items():
            if features_dim is not None:
                self.tokenizers[feature] = self._create_tokenizer(features_dim, tokenizer_information[feature], embedding_dim=embed_dim)

        # CLS token
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))

        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, dropout=dropout)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)
    
    def _create_tokenizer(self, num_features: tuple, tokenizer_info: int, embedding_dim: int = 64):
        in_features = num_features[1] if len(num_features) == 2 else num_features[0]
        layers, current_dim = [], in_features
        for i in range(tokenizer_info):
            layers.append(nn.Linear(current_dim, embedding_dim))
            if i < tokenizer_info - 1:
                layers.append(nn.ReLU())
            current_dim = embedding_dim
        return nn.Sequential(*layers)

    def forward(self, features: Dict[str, torch.Tensor], batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            features (dict): Dictionary containing the traffic features used by the encoder.
            batch_size (int): The batch size of the features

        Returns:
            Tuple[Tensor, Tensor]: 
                - x_encoded (Tensor): If encoder_output == 'cls', shape is (batch_size, 1, vehicle_embed_dim)
                                      If encoder_output == 'full', shape is (batch_size, sequence_length, vehicle_embed_dim)
                                      If encoder_output == 'current_action', shape is (batch_size, 1, vehicle_embed_dim)
                - padding_mask (Tensor): Shape (batch_size, sequence_length)
        """
        # Tokenize the features
        tokens = {}
        masks = {}
        for feature, tokenizer in self.tokenizers.items():
            tokens[feature] = tokenizer(features[feature].float())
            if len(tokens[feature].shape) == 2:
                tokens[feature] = tokens[feature].unsqueeze(1)
                masks[feature] = torch.zeros(batch_size, 1, dtype=torch.bool, device=tokens[feature].device)
            elif len(tokens[feature].shape) == 3:
                masks[feature] = (features[feature].abs().sum(dim=2) == 0)
            else:
                raise ValueError("Invalid shape for tokenized feature")
            if self.add_type_embedding:
                tokens[feature] = tokens[feature] + self.type_embedding[list(self.tokenizers.keys()).index(feature)+1]
            
        
        # Create the cls token
        cls_token = self.cls_token.expand(batch_size, 1, -1)
        cls_mask = torch.zeros(batch_size, 1, dtype=torch.bool, device=cls_token.device)
        if self.add_type_embedding:
            cls_token = cls_token + self.type_embedding[0]

        # Concatenate all tokens and masks
        x = torch.cat([cls_token, *list(tokens.values())], dim=1)
        token_keys = ['cls', *list(tokens.keys())]
        if self.encoder_output != "full":
            assert self.encoder_output in token_keys, f"Invalid encoder_output: {self.encoder_output}. Must be one of {token_keys}"
        padding_mask = torch.cat([cls_mask, *list(masks.values())], dim=1)
        if self.apply_masking == False:
            padding_mask = torch.zeros_like(padding_mask, dtype=torch.bool).to(padding_mask.device)

        # Transpose for transformer encoder: (sequence_length, batch_size, embedding_dim)
        x= x.transpose(0, 1)

        # Apply transformer encoder
        x_encoded = self.transformer_encoder(x, src_key_padding_mask=padding_mask)
        # Shape: (sequence_length, batch_size, vehicle_embed_dim)

        # Transpose back: (batch_size, sequence_length, vehicle_embed_dim)
        x_encoded = x_encoded.transpose(0, 1)

        if self.encoder_output == "full":
            return x_encoded, padding_mask

        # Extract the token from the feature that should be forwarded
        transformed_token = x_encoded[:, token_keys.index(self.encoder_output), :].unsqueeze(1)  # (batch_size, 1, vehicle_embed_dim)

        return transformed_token, padding_mask


if __name__ == "__main__":

    from utils.raw_traffic_utils import process_raw_traffic
    import torch
    seed = 42

    # set all seeds
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    batch_size = 10
    raw_traffic_features = torch.rand((batch_size, 50, 9))
    raw_traffic_features[:, raw_traffic_features.shape[1] // 2:] = 0
    encoder_features = {'raw_traffic': raw_traffic_features}


    # Define observation and tokenizer information
    observation_information = {
        "raw_traffic": (50, 9),  # (batch_size, max_num_vehicles, 3)
    }
    tokenizer_information = {
        "raw_traffic": 2,  # number of linear layers for the "vehicles" feature
    }

    # Initialize the encoder
    encoder = RawTrafficEncoder(
        observation_information=observation_information,
        tokenizer_information=tokenizer_information,
        embed_dim=64,
        num_encoder_layers=4,
        num_heads=8,
        dropout=0.1,
        encoder_output="full",
        add_type_embedding=True,
        apply_masking=True
    )

    # Forward pass
    output, padding_mask = encoder(encoder_features, batch_size)
    print("Output shape:", output.shape)
    print("Padding mask shape:", padding_mask.shape)
