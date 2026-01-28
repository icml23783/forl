import math
import torch
import torch.nn as nn

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        
        # Create a long enough 'positional encoding' matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        # Compute the div_term: exponential decay based on dimension
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        # Apply sine to even indices in the array; 2i
        pe[:, 0::2] = torch.sin(position * div_term)
        # Apply cosine to odd indices in the array; 2i+1
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # Add a batch dimension and register as buffer (non-trainable)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        Args:
            x: Tensor of shape [batch_size, seq_len, d_model]
        Returns:
            Tensor: [batch_size, seq_len, d_model] with positional encodings added.
        """
        # x has shape [batch_size, seq_len, d_model]
        # We slice the positional encoding matrix to the sequence length of x.
        x = x + self.pe[:, :x.size(1), :]
        return x

# Example usage:
if __name__ == "__main__":
    d_model = 64
    seq_len = 100
    batch_size = 32

    # Create dummy embeddings (e.g., output from an embedding layer)
    embeddings = torch.zeros(batch_size, seq_len, d_model)

    # Instantiate the positional encoding layer
    pos_enc = PositionalEncoding(d_model=d_model, max_len=5000)
    # Add positional encoding to embeddings
    encoded_embeddings = pos_enc(embeddings)
    print(encoded_embeddings.shape)  # Expected: [32, 100, 512]
