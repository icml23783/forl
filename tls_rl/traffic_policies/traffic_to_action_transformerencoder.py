import torch
from torch import nn
from traffic_policies.transformer_encoder import RawTrafficEncoder 
from typing import Tuple, Union, List, Dict

class TrafficToActionTransformerEncoder(nn.Module):
    """
    Transformer model utelizs the encoder part of the transformer model.
    """
    def __init__(
        self,
        # Encoder parameters
        observation_information: dict,
        tokenizer_information: dict,    
        encoder_features: list,
        embed_dim: int = 64,
        num_encoder_layers: int = 2,
        num_encoder_heads: int = 4,
        encoder_dropout: float = 0.1,
        apply_masking: bool = True,
        add_type_embedding: bool = True,
        encoder_output: str = "cls",
        decoder_output_dim: int = 64,
    ):
        super(TrafficToActionTransformerEncoder, self).__init__()

        self.observation_information = observation_information
        self.encoder_observation_information = {k: v for k, v in observation_information.items() if k in encoder_features}
        self.decoder_observation_information = {k: v for k, v in observation_information.items() if k not in encoder_features}

        # Initialize the encoder
        self.encoder = RawTrafficEncoder(
            observation_information=self.encoder_observation_information,
            embed_dim=embed_dim,
            tokenizer_information=tokenizer_information,
            num_encoder_layers=num_encoder_layers,
            num_heads=num_encoder_heads,
            dropout=encoder_dropout,
            encoder_output=encoder_output,
            apply_masking=apply_masking,
            add_type_embedding=add_type_embedding,
        )

        if encoder_output == "full":
            self.encoder_output_dim = embed_dim * (sum(v[0] if len(v) == 2 else 1 for v in self.encoder_observation_information.values()) + 1)
        else:
            self.encoder_output_dim = embed_dim
        self.decoder_input_dim = self.encoder_output_dim + sum(v[0] for v in self.decoder_observation_information.values())

        self.head = nn.Sequential(
            nn.Linear(self.decoder_input_dim, decoder_output_dim),
            nn.ReLU(),
        )

    def forward(self, combined_features: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Forward pass of the Transformer model.

        Args:
            combined_features (Dict[str, torch.Tensor]): Input features for the encoder and decoder.

        Returns:
            torch.Tensor: Output action embedding, shape [batch_size, embedding_dim].
        """

        encoder_features = {k: v for k, v in combined_features.items() if k in self.encoder_observation_information}
        decoder_features = {k: v for k, v in combined_features.items() if k in self.decoder_observation_information}

        first_key = list(combined_features.keys())[0]
        batch_size = combined_features[first_key].shape[0]

        # Pass features through the encoder
        encoder_outputs, _ = self.encoder(features=encoder_features, batch_size=batch_size)

        # Concatenate the encoder output with the decoder features [batch_size, self.decoder_input_dim]
        decoder_input = torch.cat([encoder_outputs.squeeze(1), *decoder_features.values()], dim=-1)

        # Pass the transformed features through the head
        output_action_embedding = self.head(decoder_input.float())

        return output_action_embedding


if __name__ == "__main__":
    raise NotImplementedError


