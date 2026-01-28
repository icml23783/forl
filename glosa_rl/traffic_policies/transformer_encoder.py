import torch
import torch.nn as nn
from typing import Tuple, Union, Dict
from collections import OrderedDict
from traffic_policies.transformer_utils import PositionalEncoding
import ast

class RawTrafficEncoder(nn.Module):
    def __init__(self, 
                 observation_information: dict,
                 tokenizer_information: dict,
                 encoder_policy_output: Union[str, Dict[str, str]], 
                 encoder_value_output: str, 
                 embed_dim: int = 64, 
                 num_encoder_layers: int = 2, 
                 num_heads: int = 4, 
                 dropout: float = 0.1, 
                 add_type_embedding: bool = True, 
                 apply_masking: bool = True,
                 apply_positional_encoding: bool = True):
        super(RawTrafficEncoder, self).__init__()
        self.encoder_policy_output = encoder_policy_output
        if isinstance(self.encoder_policy_output, str) and self.encoder_policy_output.strip().startswith('{'):
            self.encoder_policy_output = ast.literal_eval(self.encoder_policy_output)
        self.encoder_value_output = encoder_value_output
        self.apply_masking = apply_masking
        self.apply_positional_encoding = apply_positional_encoding
        valid_outputs = ["glosa_vehicles", "ego", "current_tl_action"]
        
        if isinstance(self.encoder_policy_output, dict):
            for key, value in self.encoder_policy_output.items():
                assert value in valid_outputs, f"Invalid encoder_policy_output value '{value}' for key '{key}'. Must be one of {valid_outputs}"
        elif isinstance(self.encoder_policy_output, str):
            assert encoder_policy_output in valid_outputs, f"Invalid encoder_policy_output '{encoder_policy_output}'. Must be one of {valid_outputs}"
        else:
            raise ValueError(f"Invalid encoder_policy_output '{encoder_policy_output}'. Must be a string or a dictionary")
        
        assert encoder_value_output in ["cls", "ego", "current_tl_action"], "encoder_value_output should be either 'cls' or 'ego' or 'current_tl_action'"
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

        # Positional encoding
        self.positional_encoding = PositionalEncoding(d_model=embed_dim, max_len=1000)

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

    def forward(self, features: Dict[str, torch.Tensor], batch_size: int, output_value: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            features (Dict[str, torch.Tensor]): Dictionary containing the traffic features used by the encoder.
            batch_size (int): The batch size of the features.
            output_value (bool, optional): Whether to use value output mode. Defaults to False.

        Returns:
            Returns:
                Tuple containing:
                1. Encoded output (x_encoded):
                    - If encoder_policy_output is not a dict:
                        torch.Tensor with shape:
                        * (batch_size, 1, embed_dim) for 'ego', 'cls', 'current_action' outputs
                        * (batch_size, sequence_length, embed_dim) for 'vehicles', 'id_mapping' outputs
                    - If encoder_policy_output is a dict:
                        Dict[str, torch.Tensor] containing encoded outputs for each key in encoder_policy_output
                2. Padding mask (padding_mask):
                    torch.Tensor: Boolean mask indicating padded positions
                    Shape: (batch_size, sequence_length)
        """
        # Define the output based on if the forward is done for actor or critic
        if output_value:
            output = self.encoder_value_output
        else:
            output = self.encoder_policy_output
        # Tokenize the features
        tokens = {}
        masks = {}
        # Reorder features dictionary to ensure 'raw_traffic' is first, maintaining order of other features
        # This ordering is crucial for decentralized settings where ego vehicle is at index 1
        if 'raw_traffic' in features:
            features = OrderedDict({'raw_traffic': features['raw_traffic'], **{k: v for k, v in features.items() if k != 'raw_traffic'}})

        # Tokenize the features and apply positional encoding on the features level
        for feature, tokenizer in self.tokenizers.items():
            tokens[feature] = tokenizer(features[feature].float())
            # Adapt the shape to fit the sequence if necessary and create the mask
            if len(tokens[feature].shape) == 2:
                tokens[feature] = tokens[feature].unsqueeze(1)
                masks[feature] = torch.zeros(batch_size, 1, dtype=torch.bool, device=tokens[feature].device)
            elif len(tokens[feature].shape) == 3:
                if feature == 'raw_traffic': # For now only the raw_traffic has a mask
                    masks[feature] = (features[feature].abs().sum(dim=2) == 0)
                else:
                    masks[feature] = torch.zeros(batch_size, tokens[feature].shape[1], dtype=torch.bool, device=tokens[feature].device)
            else:
                raise ValueError("Invalid shape for tokenized feature")
            # Add positional encoding
            if self.apply_positional_encoding:
                tokens[feature] = self.positional_encoding(tokens[feature])
            if self.add_type_embedding:
                tokens[feature] = tokens[feature] + self.type_embedding[list(self.tokenizers.keys()).index(feature)+1]
            
        
        # Create the cls token
        cls_token = self.cls_token.expand(batch_size, 1, -1)
        cls_mask = torch.zeros(batch_size, 1, dtype=torch.bool, device=cls_token.device)
        if self.add_type_embedding:
            cls_token = cls_token + self.type_embedding[0]

        # Concatenate all tokens and masks
        x = torch.cat([cls_token, *list(tokens.values())], dim=1)
        token_keys = {'cls': 1, **{k: v.shape[1] for k, v in tokens.items()}}
        padding_mask = torch.cat([cls_mask, *list(masks.values())], dim=1)
        if self.apply_masking == False:
            padding_mask = torch.zeros_like(padding_mask, dtype=torch.bool).to(padding_mask.device)

        # Prepare input for transformer encoder: (sequence_length, batch_size, embedding_dim)
        x = x.transpose(0, 1)  # Swap batch and sequence dimensions

        # Process through transformer encoder with padding mask
        x_encoded = self.transformer_encoder(
            src=x,
            src_key_padding_mask=padding_mask
        )

        # Restore original shape: (batch_size, sequence_length, embedding_dim)
        x_encoded = x_encoded.transpose(0, 1)

        if isinstance(output, dict):
            o = {}
            for key, value in output.items():
                o[key] = self._get_output(x_encoded, value, token_keys, features)
            return o, padding_mask
        else:
            return self._get_output(x_encoded, output, token_keys, features), padding_mask
        
    def _get_output(self, x_encoded: torch.Tensor, output_key: str, token_keys: dict, input_features: dict) -> torch.Tensor:
        if output_key == "ego":
            first_vehicle_index, last_vehicle_index = self._get_relevant_indexes(token_keys, "raw_traffic")
            # the ego index is always the first position in the vehicles tokens and is always length 1
            first_ego_index = first_vehicle_index
            last_ego_index = first_ego_index + 1
            return x_encoded[:, first_ego_index:last_ego_index, :]
        
        if output_key == "cls":
            first_cls_index, last_cls_index = self._get_relevant_indexes(token_keys, "cls")
            return x_encoded[:, first_cls_index:last_cls_index, :]
        
        if output_key == "glosa_vehicles":
            # First extract the vehicle embeddings
            first_vehicle_index, last_vehicle_index = self._get_relevant_indexes(token_keys, "raw_traffic")
            x_encoded = x_encoded[:, first_vehicle_index:last_vehicle_index, :]
            # Delete values where the id_mapping is 0
            if len(input_features['id_mapping'].shape) == 2:
                filtered_x_encoded = x_encoded * input_features['id_mapping'].unsqueeze(-1)            
            else:
                filtered_x_encoded = x_encoded * input_features['id_mapping']
            return filtered_x_encoded
        
        if output_key == "current_tl_action":
            first_tl_action_index, last_tl_action_index = self._get_relevant_indexes(token_keys, "current_tl_action")
            return x_encoded[:, first_tl_action_index:last_tl_action_index, :]

        raise ValueError(f"Invalid output mode: {output_key}")
    
    def _get_relevant_indexes(self, token_keys: dict, target_key: str) -> Tuple[int, int]:
        """
        Get the start and end indexes of the relevant tokens for the target key
        """
        start_index = 0
        end_index = 0
        for key, value in token_keys.items():
            if key == target_key:
                end_index = start_index + value
                return start_index, end_index
            start_index += value
        raise ValueError(f"Target key {target_key} not found in token_keys")


if __name__ == "__main__":
    raise NotImplementedError("This module is not yet implemented")
