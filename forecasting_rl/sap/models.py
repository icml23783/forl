import torch
import torch.nn as nn
import math
from collections import deque
import torch.nn.functional as F
from dataclasses import dataclass, asdict
from typing import Optional, Dict, Any, Tuple

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 500):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch_size, seq_len, d_model)
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len, :]

class ActionPredictionTransformer(nn.Module):
    """
    ActionPredictor supports two modes:
      - direct: predict future actions from given state-action sequence
      - sim: use a trained world model and agent to simulate future rollouts then predict actions
    """
    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        emb_dim: int = 128,
        nhead: int = 8,
        num_layers: int = 3,
        horizon: int = 10,
        dropout: float = 0.1,
        hidden_dim: int = 256,
        continuous_actions: bool = False
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.horizon = horizon
        self.continuous_actions = continuous_actions
        # Encoders
        self.state_encoder = nn.Sequential(
            nn.Linear(obs_dim, emb_dim),
            nn.ReLU(),
        )
        if continuous_actions:
            self.action_emb = nn.Linear(n_actions, emb_dim)
        else:
            self.action_emb = nn.Embedding(n_actions, emb_dim)

        self.feature_encoder = nn.Sequential(
            nn.Linear(hidden_dim, emb_dim*2),
            nn.ReLU(),
            nn.Linear(emb_dim*2, emb_dim*2),
            nn.ReLU(),
        )

        # Transformer setup
        self.embed_dim = emb_dim * 2
        self.pos_encoder = PositionalEncoding(self.embed_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.embed_dim,
            nhead=nhead,
            dim_feedforward=emb_dim * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Classifier outputs horizon actions in parallel
        self.classifier = nn.Linear(self.embed_dim, horizon * n_actions)

    def forward(self, s_seq: torch.Tensor, a_seq: torch.Tensor, features: torch.Tensor = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Direct mode forward:
        Args:
            s_seq: (B, L, obs_dim)  sequence of states
            a_seq: (B, L)           sequence of actions
        Returns:
            logits: (B, horizon, n_actions)
        """
        B, L, _ = s_seq.size()
        # Encode states and actions
        z = self.state_encoder(s_seq.view(-1, self.obs_dim)).view(B, L, -1)
        ae = self.action_emb(a_seq)  # (B, L, emb_dim)
        if len(ae.shape) == 4:
            ae = ae.view(B, L, -1)
        x = torch.cat([z, ae], dim=-1)
        if features.sum() != 0:
            features = self.feature_encoder(features.view(B, -1)).unsqueeze(1)
            x = torch.cat([features,x], dim=1)
        x = self.pos_encoder(x)
        y = self.transformer(x)
        out = y[:, -1, :]
        if self.continuous_actions:
            return self.classifier(out).view(B, self.horizon, -1)
        else:
            logits = self.classifier(out).view(B, self.horizon, self.n_actions)
            actions = torch.argmax(logits, dim=-1)
            return logits, actions

    def predict_with_simulation(
        self,
        hist_s: torch.Tensor,
        hist_a: torch.Tensor,
        worldmodel,
        agent,
    ) -> torch.Tensor:
        """
        Simulation-based mode:
        - hist_s: (B, seq_len, obs_dim) history of past states
        - hist_a: (B, seq_len)          history of past actions
        - worldmodel: an RNNWorldModel instance
        - agent: a PPO or other policy with .predict()
        Returns:
            logits: (B, horizon, n_actions)
        """
        device = hist_s.device
        B, seq_len, _ = hist_s.size()
        # Initialize history deques
        hist_s_deque = deque(torch.unbind(hist_s, dim=1), maxlen=seq_len)
        hist_a_deque = deque(torch.unbind(hist_a, dim=1), maxlen=seq_len)

        sim_states = []
        sim_actions = []
        for _ in range(self.horizon):
            # Prepare input for world model
            s_in = torch.stack(list(hist_s_deque), dim=1)
            a_in = torch.stack(list(hist_a_deque), dim=1)
            with torch.no_grad():
                s_pred, _ = worldmodel(s_in.to(device), a_in.to(device))
            # Predict action from model-free agent
            a_pred, _ = agent.predict(s_pred.cpu().numpy(), deterministic=True)
            a_pred = torch.tensor(a_pred, device=device)
            # Update history
            hist_s_deque.append(s_pred)
            hist_a_deque.append(a_pred)
            # Collect rollout for the prediction
            sim_states.append(s_pred)
            sim_actions.append(a_pred)

        # Build simulated rollout of length horizon
        sim_states = torch.stack(sim_states, dim=1)  # (B, horizon, obs_dim)
        sim_actions = torch.stack(sim_actions, dim=1) # (B, horizon)
        # Merge the past states/actions and the simulated rollout
        s_seq = torch.cat([hist_s, sim_states], dim=1) # (B, seq_len + horizon, obs_dim)
        a_seq = torch.cat([hist_a, sim_actions], dim=1) # (B, seq_len + horizon)
        # Do forwad pass on the past states/actions and the simulated rollout
        return self(s_seq, a_seq)

class ActionPredictionMLP(nn.Module):
    def __init__(
        self,
        MLP_architecture: str,
        obs_dim: int,
        n_actions: int,
        horizon: int,
        feature_dim: int = 0,
        use_features: bool = False,
        continuous_actions: bool = False
    ):
        super().__init__()
        self.continuous_actions = continuous_actions
        self.n_actions = n_actions
        self.use_features = use_features
        self.MLP_architecture = [int(dim) for dim in MLP_architecture.split(",")]
        if use_features:
            self.MLP_architecture.insert(0, feature_dim+obs_dim+n_actions)
        else:
            self.MLP_architecture.insert(0, obs_dim+n_actions)
        self.MLP_architecture.append(n_actions*horizon)
        arch = self.MLP_architecture  # e.g., [in_dim, h1, h2, out_dim]
        layers = [] 
        for i, (inp, out) in enumerate(zip(arch[:-1], arch[1:])):
            layers.append(nn.Linear(inp, out))
            if i < len(arch) - 2:       # add ReLU between linear layers, not after last
                layers.append(nn.ReLU()) # or nn.ReLU(inplace=True)

        self.MLP = nn.Sequential(*layers)
    
    def forward(self, s_seq: torch.Tensor, a_seq: torch.Tensor, features: torch.Tensor = None) -> torch.Tensor:
        if len(s_seq.shape) == 4:
            s_seq = s_seq.flatten(start_dim=2)
        if len(s_seq.shape) == 2: 
            s_seq = s_seq.unsqueeze(1) # (B, 1, L) in teh case there is no sequence of states given 
        B, L, _ = s_seq.size()
        if not self.continuous_actions:
            action_one_hot = F.one_hot(a_seq, self.n_actions).squeeze()
        else:
            action_one_hot = a_seq.squeeze(dim=-2)
        if self.use_features:
            x = torch.cat([features.squeeze(dim=-2), s_seq.squeeze(dim=1), action_one_hot], dim=-1)
        else:
            x = torch.cat([s_seq.squeeze(dim=1), action_one_hot], dim=-1)
        logits = self.MLP(x).view(B, -1, self.n_actions)
        if self.continuous_actions:
            return logits
        else:
            actions = torch.argmax(logits, dim=-1)
            return logits, actions


@dataclass
class PredictorConfig:
    architecture_type: str        # "transformer" | "MLP"
    obs_dim: int
    n_actions: int
    seq_len: int
    horizon: int
    use_hidden_features: bool
    hidden_dim: int               # 0 if not used / or 1 if argmax trick
    continuous_actions: bool
    # transformer-only
    emb_dim: int = 0
    nhead: int = 0
    num_layers: int = 0
    dropout: float = 0.0
    # MLP-only
    MLP_architecture: str = ""    # e.g. "64,64,64"
    # version
    version: str = "predictor-ckpt-v1"

def save_predictor_ckpt(model, path: str, cfg: PredictorConfig,
                        training_meta: Optional[Dict[str, Any]] = None):
    torch.save({
        "config": cfg,
        "state_dict": model.state_dict(),
        "training_meta": training_meta or {}
    }, path)

def build_predictor_from_cfg(cfg: PredictorConfig):
    if cfg.architecture_type == "transformer":
        return ActionPredictionTransformer(
            obs_dim   = cfg.obs_dim,
            n_actions = cfg.n_actions,
            emb_dim   = cfg.emb_dim,
            nhead     = cfg.nhead,
            num_layers= cfg.num_layers,
            horizon   = cfg.horizon,
            dropout   = cfg.dropout,
            hidden_dim= cfg.hidden_dim,
            continuous_actions=cfg.continuous_actions,
        )
    elif cfg.architecture_type == "MLP":
        assert cfg.seq_len == 1, "MLP expects seq_len==1"
        return ActionPredictionMLP(
            MLP_architecture = cfg.MLP_architecture,
            obs_dim          = cfg.obs_dim,
            n_actions        = cfg.n_actions,
            horizon          = cfg.horizon,
            feature_dim      = (cfg.hidden_dim if cfg.use_hidden_features else None),
            use_features     = cfg.use_hidden_features,
            continuous_actions=cfg.continuous_actions,
        )
    else:
        raise ValueError(f"Unknown architecture_type: {cfg.architecture_type}")

def load_predictor(ckpt_path: str, device: Optional[str | torch.device] = None):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    blob = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = blob["config"]
    model = build_predictor_from_cfg(cfg).to(device)
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return model, cfg, blob.get("training_meta", {})


if __name__ == '__main__':
    # Sanity check
    B, seq_len, obs_dim, n_actions, horizon = 4, 5, 8, 4, 3
    model = ActionPredictionTransformer(obs_dim, n_actions, emb_dim=32, horizon=horizon, seq_len=seq_len)
    s_seq = torch.randn(B, seq_len, obs_dim)
    a_seq = torch.randint(0, n_actions, (B, seq_len))
    logits = model(s_seq, a_seq)
    print('direct logits:', logits.shape)