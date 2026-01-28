from numpy._core.numeric import True_
import torch
import torch.nn as nn

MODEL_REGISTRY = {
    "rnn": lambda cfg: RNNWorldModel(
        cfg["obs_dim"], cfg["n_actions"],
        latent_dim=cfg["latent_dim"],
        num_layers=cfg["num_layers"],
        dropout=cfg["dropout"],
        # add args your RNNWorldModel expects; ignore unused like nhead
    ),
    "transformer": lambda cfg: TransformerWorldModel(
        cfg["obs_dim"], cfg["n_actions"],
        hidden_dim=cfg["hidden_dim"],
        latent_dim=cfg["latent_dim"],
        num_layers=cfg["num_layers"],
        nhead=cfg["nhead"],
        dropout=cfg["dropout"],
        # add any other constructor args here
    ),
}


class RNNWorldModel(nn.Module):
    def __init__(self, obs_dim, n_actions, latent_dim=64, num_layers=1, **kwargs):
        super().__init__()
        # encode state
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, latent_dim),
            nn.ReLU(),
        )
        # embed action
        self.action_emb = nn.Embedding(n_actions, latent_dim)
        # recurrent core
        self.rnn = nn.LSTM(input_size=latent_dim*2,
                          hidden_size=latent_dim,
                          batch_first=True,
                          num_layers=num_layers)
        # decode next state
        self.decoder     = nn.Linear(latent_dim, obs_dim)

    def forward(self, s_seq, a_seq, hidden=None):
        # s_seq: (B, L, obs_dim), a_seq: (B, L)
        B, L, _ = s_seq.size()
        # encode all s_t
        z = self.encoder(s_seq.view(B*L, -1))          # (B*L, latent)
        z = z.view(B, L, -1)                           # (B, L, latent)
        # zero_z = torch.zeros_like(z[:, 0, :]).unsqueeze(1)
        # z = torch.cat([z, zero_z], dim=1) # add a zero vector to the first position to match the length of the action sequence
        # embed actions
        ae = self.action_emb(a_seq)                    # (B, L, latent)
        # concat and run RNN
        rnn_in = torch.cat([z, ae], dim=-1)            # (B, L, 2*latent)
        out, (h, c)  = self.rnn(rnn_in, hidden)             # out: (B, L, latent)
        # decode predictions
        s_pred = self.decoder(out)                     # (B, L, obs_dim)
        # return only the last prediction
        s_pred = s_pred[:, -1, :]
        return s_pred, (h, c)


class TransformerWorldModel(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        latent_dim: int,
        num_layers: int,
        nhead: int,
        max_seq_len: int=100,
        dropout: float=0.1,
        hidden_dim: int=256,
        continuous_actions: bool = True,
        **kwargs
    ):
        super().__init__()
        # check if the env is continuous
        self.continuous_actions = continuous_actions
        self.n_actions = n_actions
        # state encoder
        self.state_enc = nn.Sequential(
            nn.Linear(obs_dim, latent_dim),
            nn.ReLU(),
        )
        # feature encoder
        self.feature_encoder = nn.Sequential(
            nn.Linear(hidden_dim, latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(),
        )
        # action embedding
        if self.continuous_actions:
            self.action_emb = nn.Linear(n_actions, latent_dim)
        else:
            self.action_emb = nn.Embedding(n_actions, latent_dim)
        # project concat([z, a]) → model_dim
        self.input_proj = nn.Linear(latent_dim * 2, latent_dim)
        # positional embeddings
        self.pos_emb = nn.Embedding(max_seq_len, latent_dim)
        # transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=latent_dim,
            nhead=nhead,
            dim_feedforward=4 * latent_dim,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        # decode final-hidden → next state
        self.decoder = nn.Linear(latent_dim, obs_dim)

    def forward(self, s_seq: torch.Tensor, a_seq: torch.LongTensor, features: torch.Tensor = None):
        """
        Args:
          s_seq : (B, L, obs_dim)
          a_seq : (B, L)  with values in [0..n_actions-1]
        Returns:
          s_pred : (B, obs_dim)  = prediction of s_{t+L}
        """
        if len(s_seq.shape) == 4:
            s_seq = s_seq.flatten(start_dim=2)
        B, L, _ = s_seq.shape
        # encode states → (B, L, latent_dim)
        z = self.state_enc(s_seq.view(B*L, -1)).view(B, L, -1)
        # embed actions → (B, L, latent_dim)
        if self.continuous_actions:
            ae = self.action_emb(a_seq.float())
        else:
            ae = self.action_emb(a_seq.to(dtype=torch.long))
        # fuse → (B, L, 2*latent) then project → (B, L, latent)
        if len(ae.shape) > len(z.shape):
            ae = ae.squeeze()
        x = self.input_proj(torch.cat([z, ae], dim=-1))
        if features is not None: 
            if features.sum() != 0:
                features = self.feature_encoder(features.view(B, -1)).unsqueeze(1)
                x = torch.cat([features,x], dim=1)
                L = L+1
        # add positional encoding
        positions = torch.arange(L, device=s_seq.device).unsqueeze(0).expand(B, L)
        x = x + self.pos_emb(positions)
        # transformer (batch_first=True) → (B, L, latent)
        x = self.transformer(x)
        # decode only the last token
        s_pred = self.decoder(x[:, -1, :])
        return s_pred, None