import torch
from torch import nn
from traffic_policies.transformer_decoder import ActionDecoder
from traffic_policies.transformer_encoder import RawTrafficEncoder 
from typing import Tuple, Union, List, Dict

class TrafficToActionTransformer(nn.Module):
    """
    Transformer model that combines the RawTrafficEncoder and ActionDecoder.
    Takes raw traffic features and current action as input and outputs the next action embedding.
    """
    def __init__(
        self,
        # Encoder parameters
        observation_information: dict,
        tokenizer_information: dict,    
        encoder_features: list,
        embed_dim: int = 128,
        num_encoder_layers: int = 2,
        num_encoder_heads: int = 4,
        encoder_dropout: float = 0.1,
        encoder_output: str = "cls",
        type_embedding: bool = True,
        # Decoder parameters
        num_actions: int = 4,
        decoder_embed_dim: int = 128,
        num_decoder_layers: int = 2,
        num_decoder_heads: int = 4,
        decoder_dim_feedforward: int = 128,
        decoder_head_dim: int = 64,
        decoder_dropout: float = 0.1,
        apply_masking: bool = True,
    ):
        super(TrafficToActionTransformer, self).__init__()
        self.head_dim = decoder_head_dim

        self.encoder_observations_information = {k: v for k, v in observation_information.items() if k in encoder_features}
        self.decoder_observations_information = {k: v for k, v in observation_information.items() if k not in encoder_features}

        # Initialize the encoder
        self.encoder = RawTrafficEncoder(
            observation_information=self.encoder_observations_information,
            tokenizer_information=tokenizer_information,
            num_encoder_layers=num_encoder_layers,
            num_heads=num_encoder_heads,
            dropout=encoder_dropout,
            encoder_output=encoder_output,
            apply_masking=apply_masking,
            add_type_embedding=type_embedding,
            embed_dim=embed_dim,
        )

        # Initialize the decoder
        self.decoder = ActionDecoder(
            observation_information=self.decoder_observations_information,
            tokenizer_information=tokenizer_information,
            embed_dim=decoder_embed_dim,
            num_layers=num_decoder_layers,
            n_heads=num_decoder_heads,
            dim_feedforward=decoder_dim_feedforward,
            head_dim=decoder_head_dim,
            dropout=decoder_dropout,
            add_type_embedding=type_embedding,
        )

    def forward(self, combined_features: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Forward pass of the Transformer model.

        Args:
            combined_features (Dict[str, torch.Tensor]): Input features for the encoder and decoder.

        Returns:
            torch.Tensor: Output action embedding, shape [batch_size, decoder_head_dim].
        """
        encoder_features = {k: v for k, v in combined_features.items() if k in self.encoder_observations_information}
        decoder_features = {k: v for k, v in combined_features.items() if k in self.decoder_observations_information}

        first_key = list(combined_features.keys())[0]
        batch_size = combined_features[first_key].shape[0]
        device = combined_features[first_key].device

        # Pass features through the encoder
        encoder_outputs, padding_mask = self.encoder(features=encoder_features, batch_size=batch_size)

        # Prepare padding mask for the decoder
        if self.encoder.encoder_output == "full":
            decoder_padding_mask = padding_mask
        else:
            decoder_padding_mask = None  # No padding mask needed for CLS token output

        # Pass encoder outputs and current action through the decoder
        output_action_embedding = self.decoder(
            encoder_outputs=encoder_outputs,
            features=decoder_features,
            padding_mask=decoder_padding_mask,
        )

        return output_action_embedding


if __name__ == "__main__":
    # Parameters
    batch_size = 32
    max_num_vehicles = 100
    raw_features = torch.tensor([10, 75, 2])  # -> (speed, distance, tl_index)
    raw_features = raw_features.repeat(batch_size, max_num_vehicles, 1).float()
    raw_features[:, max_num_vehicles//2:] = torch.zeros_like(raw_features[:, max_num_vehicles//2:])

    current_action = torch.randint(0, 3, (batch_size,))
 
    # Initialize the transformer model
    transformer = TrafficToActionTransformer(
        num_features=6,
        embed_dim=64,
        num_encoder_layers=2,
        num_encoder_heads=4,
        encoder_dropout=0.1,
        encoder_output="full",  # or "cls"
        add_type_embedding=True,
        num_actions=4,
        decoder_embed_dim=64,
        num_decoder_layers=2,
        num_decoder_heads=4,
        decoder_dim_feedforward=128,
        decoder_head_dim=32,
        decoder_dropout=0.1,
    )

    # Forward pass
    output_action_embedding = transformer(raw_features, current_action)

    # Output shape
    print("Output action embedding shape:", output_action_embedding.shape)  # Expected: [batch_size, decoder_head_dim]


