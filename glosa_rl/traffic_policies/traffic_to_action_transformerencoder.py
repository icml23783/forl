import torch
from torch import nn
from traffic_policies.transformer_encoder import RawTrafficEncoder 
from typing import Tuple, Union, List, Dict

class TrafficToActionTransformerEncoder(nn.Module):
    """
    Transformer model that utilizes the encoder part of the transformer architecture to process traffic data and generate actions.
    The remaining features within the observation are concatenated to the output of the encoder and passed through a linear layer to generate the action embedding.
    """
    def __init__(
        self,
        # Encoder parameters
        observation_information: dict,
        tokenizer_information: dict,
        encoder_policy_output: str,
        encoder_value_output: str,
        encoder_features: list,
        embed_dim: int = 128,
        num_encoder_layers: int = 2,
        num_encoder_heads: int = 4,
        encoder_dropout: float = 0.1,
        apply_masking: bool = True,
        add_type_embedding: bool = True,
        decoder_output_dim: int = 64,
        features_to_ignore: List[str] = ['id_mapping'],
    ):
        super(TrafficToActionTransformerEncoder, self).__init__()
        self.features_to_ignore = features_to_ignore

        self.observation_information = observation_information
        self.encoder_observation_information = {k: v for k, v in observation_information.items() if k in encoder_features}
        self.decoder_observation_information = {k: v for k, v in observation_information.items() if k not in encoder_features}
        self.decoder_observation_information = {k: v for k, v in self.decoder_observation_information.items() if k not in self.features_to_ignore}
        # Initialize the encoder
        self.encoder = RawTrafficEncoder(
            observation_information=self.encoder_observation_information,
            tokenizer_information=tokenizer_information,
            encoder_policy_output=encoder_policy_output,
            encoder_value_output=encoder_value_output,
            num_encoder_layers=num_encoder_layers,
            num_heads=num_encoder_heads,
            dropout=encoder_dropout,
            apply_masking=apply_masking,
            add_type_embedding=add_type_embedding,
        )

        self.decoder_input_dim = embed_dim + sum(v[0] for v in self.decoder_observation_information.values())

        self.head = nn.Sequential(
            nn.Linear(self.decoder_input_dim, decoder_output_dim),
            nn.ReLU(),
        )

    def forward(self, combined_features: Dict[str, torch.Tensor], **kwargs) -> torch.Tensor:
        """
        Forward pass of the Transformer model.

        Args:
            combined_features (Dict[str, torch.Tensor]): Input features for the encoder and decoder.

        Returns:
            torch.Tensor: Output action embedding, shape [batch_size, embedding_dim].
        """
        #print({k: v.shape for k, v in combined_features.items()})
        encoder_features = {k: v for k, v in combined_features.items() if k in self.encoder_observation_information or k in self.features_to_ignore}    
        decoder_features = {k: v for k, v in combined_features.items() if k in self.decoder_observation_information}
        decoder_features = {k: v for k, v in decoder_features.items() if k not in self.features_to_ignore}

        # Get the batch size
        first_key = list(combined_features.keys())[0]
        batch_size = combined_features[first_key].shape[0]

        # Pass features through the transformer encoder
        encoder_outputs, _ = self.encoder(features=encoder_features, batch_size=batch_size, **kwargs)

        if isinstance(encoder_outputs, dict):
            if len(decoder_features) != 0:
                raise ValueError("Encoder outputs are a dictionary but there are still decoder features to process")
            output_action_embedding = encoder_outputs
        else:
            # Concatenate the encoder output with the decoder features
            decoder_input = torch.cat([encoder_outputs.squeeze(1), *decoder_features.values()], dim=-1)

            # Pass the transformed features through the head
            output_action_embedding = self.head(decoder_input.float())

        return output_action_embedding


if __name__ == "__main__":
    raise NotImplementedError("This module is not yet implemented.")


