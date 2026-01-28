import torch
from torch import nn
import torch.nn.functional as F

class ActionDecoder(nn.Module):
    """
    Transformer-based decoder that takes the processed embeddings of the raw traffic encoder (either the cls token or the full sequence)
    as input and generates the action for the traffic light system. The decoder uses the old action along with additional features as input to predict the new action.
    """
    def __init__(
        self,
        observation_information: dict,
        tokenizer_information: dict,
        embed_dim: int = 1024,
        num_layers: int = 6,
        n_heads: int = 8,
        dim_feedforward: int = 512,
        head_dim: int = 64,  # The dimension of the output which will then be the input for the action and value heads
        dropout: float = 0.1,
        add_type_embedding: bool = False,
    ):
        super(ActionDecoder, self).__init__()
        assert 'current_action' in observation_information, "The current action must be included in the observation information in our current implementation"

        self.tokenizers = nn.ModuleDict()
        for feature, features_dim in observation_information.items():
            if features_dim is not None:
                self.tokenizers[feature] = self._create_tokenizer(features_dim, tokenizer_information[feature], embed_dim)  
        
        if add_type_embedding:
            self.type_embedding = nn.Parameter(torch.randn(len(list(observation_information.keys())), 1, embed_dim))
        self.add_type_embedding = add_type_embedding

        # Transformer decoder layer
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=embed_dim,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="relu",
        )

        # Transformer decoder
        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=num_layers,
        )

        # Output layer to map decoder outputs to action embeddings
        self.output_layer = nn.Linear(embed_dim, head_dim)
    
    def _create_tokenizer(self, num_features: tuple, tokenizer_info: int, embedding_dim: int = 64):
        in_features = num_features[1] if len(num_features) == 2 else num_features[0]
        layers, current_dim = [], in_features
        for i in range(tokenizer_info):
            out_dim = embedding_dim if i == tokenizer_info - 1 else tokenizer_info
            layers.append(nn.Linear(current_dim, out_dim))
            if i < tokenizer_info - 1:
                layers.append(nn.ReLU())
            current_dim = out_dim
        return nn.Sequential(*layers)

    def forward(self, encoder_outputs, features, padding_mask):
        """
        Forward pass for the decoder.

        Args:
            encoder_outputs (torch.Tensor): Output of the encoder, shape [batch_size, seq_len, hidden_dim].
            features (dict): A dictionary containing input features. Must contain 'current_action'.
            padding_mask (torch.Tensor, optional): Padding mask from the encoder, shape [batch_size, seq_len]. Defaults to None.

        Returns:
            torch.Tensor: Action embeddings, shape [batch_size, head_dim].
        """
        # Tokenize the features
        assert 'current_action' in features, "The current action must be included in the features"
        tokens = {}
        for feature, tokenizer in self.tokenizers.items():
            tokens[feature] = tokenizer(features[feature].float()).unsqueeze(1) # [batch_size, 1, hidden_dim]
            if self.add_type_embedding:
                tokens[feature] = tokens[feature] + self.type_embedding[list(self.tokenizers.keys()).index(feature)]

        # Transpose encoder outputs to shape [seq_len, batch_size, hidden_dim]
        encoder_outputs = encoder_outputs.transpose(0, 1)  # [seq_len, batch_size, hidden_dim]

        # Transpose the query embeddings to shape [num_queries, batch_size, hidden_dim]
        query = torch.cat([tokens[feature] for feature in self.tokenizers.keys()], dim=1)  # [batch_size, num_queries, hidden_dim]
        query = query.transpose(0, 1)  # [num_queries, batch_size, hidden_dim]

        # Decode the sequence
        decoder_outputs = self.transformer_decoder(
            tgt=query,
            memory=encoder_outputs,
            memory_key_padding_mask=padding_mask,
        )  # [1, batch_size, hidden_dim]

        # Extract the transformed current_action token
        decoder_outputs = decoder_outputs[list(self.tokenizers.keys()).index("current_action")]  # [1, batch_size, hidden_dim]

        # Map decoder outputs to action embeddings
        output_action_embedding = self.output_layer(decoder_outputs)  # [batch_size, head_dim]

        return output_action_embedding


if __name__ == "__main__":
    import torch
    import torch.nn.functional as F

    # Parameters
    batch_size = 32
    max_num_vehicles = 100
    embed_dim = 64
    current_action = torch.randint(0, 4, (batch_size,))  # Assuming actions are in the range [0, 3]

    # Simulate input tensor as would be output from the encoder
    # For testing purposes, we'll create a tensor where half of the vehicle data is zero (padded)
    input_tensor = torch.rand(batch_size, max_num_vehicles, 3)  # Example input features
    input_tensor[:, max_num_vehicles // 2 :, :] = 0  # Zero out half of the vehicles

    # Create the padding mask based on the input tensor
    # Positions with zeroed input (sum == 0) are considered padding (True)
    padding_mask = (input_tensor.abs().sum(dim=2) == 0)  # Shape: [batch_size, max_num_vehicles]

    # Include the CLS token in the padding mask (CLS token is not padding)
    cls_padding = torch.zeros(batch_size, 1, dtype=torch.bool)
    padding_mask = torch.cat([cls_padding, padding_mask], dim=1)  # Shape: [batch_size, max_num_vehicles + 1]

    # Create a dummy encoder output tensor
    # For testing, we'll use random data to simulate encoder outputs
    encoder_output = torch.rand(batch_size, max_num_vehicles + 1, embed_dim)

    # Initialize the decoder
    decoder = ActionDecoder(num_actions=4, embed_dim=embed_dim, head_dim=64)

    # Forward pass through the decoder with the padding mask
    output = decoder(encoder_output, current_action, padding_mask=padding_mask)

    # Print the output shape
    print("Output shape:", output.shape)  # Expected shape: (batch_size, head_dim)