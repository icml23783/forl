import logging
import os
from dataclasses import dataclass, asdict
from typing import Optional, Dict, Any
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wmu.models import MODEL_REGISTRY

@dataclass
class WorldModelConfig:
    model_type: str                 # "rnn" | "transformer"
    obs_dim: int
    n_actions: int
    seq_len: int
    use_hidden_features: bool
    hidden_dim: int                 # set to 0 if not used
    hidden_features_depth: int      # e.g., -2
    latent_dim: int
    num_layers: int
    nhead: int
    dropout: float
    continuous_actions: bool = False

def save_checkpoint(model, path: str, cfg: WorldModelConfig,
                    training_meta: Optional[Dict[str, Any]] = None):
    ckpt = {
        "config": asdict(cfg),
        "state_dict": model.state_dict(),
        "training_meta": training_meta or {},  # e.g., best_val_loss, epoch
    }
    torch.save(ckpt, path)


def load_wmu(ckpt_path: str, device: str | torch.device = None):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt = torch.load(
        ckpt_path,
        map_location=device,
        weights_only=False,
    )
    cfg = ckpt["config"]
    model_type = cfg["model_type"]

    if model_type not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model_type={model_type} in checkpoint")

    model = MODEL_REGISTRY[model_type](cfg).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, cfg, ckpt.get("training_meta", {})


def setup_logging(experiment_dir: str) -> logging.Logger:
    '''Set up logging to both file and console.'''
    logger = logging.getLogger('training')
    logger.setLevel(logging.INFO)

    # File handler
    log_file = os.path.join(experiment_dir, 'training.log')
    fh = logging.FileHandler(log_file)
    fh.setLevel(logging.INFO)

    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)

    # Formatter
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger