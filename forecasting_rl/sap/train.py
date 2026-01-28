import argparse
import json
import h5py
import os
import time
import sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wmu.feature_hooks import reconstruct_layer_features
import multiprocessing
from typing import Optional, List

from stable_baselines3 import PPO
from sap.models import ActionPredictionTransformer, ActionPredictionMLP, PredictorConfig, save_predictor_ckpt, load_predictor
from wmu.models import RNNWorldModel
from common.helpers import setup_logging  # Import your logging setup
from common.utils import resolve_group_name_dirs

def test_predictor(best_predictor_path: str, dataset_path: str, configs: dict, device: str="cuda", idx_to_use: Optional[List[int]] = None):
    predictor, cfg, metas = load_predictor(best_predictor_path, device)
    predictor.eval()

    criterion = nn.CrossEntropyLoss() if not configs['continuous_actions'] else nn.MSELoss()

    test_ds = PredictorDataset(
        dataset_path,
        cfg['seq_len'],
        cfg['horizon'],
        cfg['use_hidden_features'],
        configs['hidden_features_depth'],
        continuous_actions=cfg['continuous_actions'],
        idx_to_use=idx_to_use
    )
    test_loader = DataLoader(test_ds, batch_size=128, shuffle=False, num_workers=4)
    acc = {h: [] for h in range(cfg['horizon'])}
    full_acc = []
    mean_error = {h: [] for h in range(cfg['horizon'])}
    test_loss = 0
    with torch.no_grad():
        for s_seq, a_seq, a_target, h in tqdm(test_loader, desc="Testing", disable=True):
            s_seq, a_seq, a_target, h = s_seq.to(device), a_seq.to(device), a_target.to(device), h.to(device)
            if cfg['continuous_actions']:
                actions = forward_batch(predictor, s_seq, a_seq, h)
                B = actions.size(0)
            else:
                logits, actions = forward_batch(predictor, s_seq, a_seq, h)
                B = logits.size(0)
            if not cfg['continuous_actions']:
                loss = criterion(logits.view(B*cfg['horizon'], -1), a_target.view(-1))
            else:
                loss = criterion(actions, a_target)
            test_loss += loss.item() * B
            if not cfg['continuous_actions']:
                for h in range(cfg['horizon']):
                    if len(actions.shape) != len(a_target.shape):
                        acc[h].extend((actions[:, h] == a_target.squeeze(dim=-1)[:, h]).tolist())
                    else:
                        acc[h].extend((actions[:, h] == a_target[:, h]).tolist())
                    if len(actions.shape) != len(a_target.shape):
                        a_target = a_target.squeeze(dim=-1)
                    full_results = (actions == a_target).all(dim=1).tolist()
                    full_acc.extend(full_results)
            else:
                for h in range(cfg['horizon']):
                    mean_error[h].extend((actions[:, h] - a_target[:, h]).abs().mean(dim=-1).tolist())
    test_loss /= len(test_loader.dataset)
    if not cfg['continuous_actions']:
        acc = {h: sum(acc[h]) / len(acc[h]) for h in range(cfg['horizon'])}
        print(f"Test Loss: {test_loss:.4f}; Acc: {acc}, Full Acc: {sum(full_acc) / len(full_acc):.4f}")
        return sum(full_acc) / len(full_acc)
    else:
        mean_errors_dict = {k: np.array(mean_error[k]).mean().item() for k in mean_error.keys()}
        full_mean_error = np.sum(list(mean_errors_dict.values())).item()
        print(f"Test Loss: {test_loss:.4f}; Mean Error: {mean_errors_dict}; Sum of Errors: {full_mean_error}")
        return mean_errors_dict, full_mean_error


class PredictorDataset(Dataset):
    def __init__(
        self,
        h5_path: str,
        seq_len: int,
        horizon: int,
        use_hidden_features: bool,
        hidden_features_depth: int,
        continuous_actions: bool = False,
        idx_to_use: Optional[List[int]] = None
    ):
        f = h5py.File(h5_path, 'r')
        self.obs     = f['observations']   # (N+1, obs_dim)
        self.actions = f['actions']        # (N,)
        self.episode = f['episode']        # (N,)
        if use_hidden_features:
            self.all_hidden_features, self.hidden_feature_layer_indices = reconstruct_layer_features(f, prefix="features_")
            # check the hidden features and assign the correct one
            # the features are named 1-N but in the config we pass the depth with -1 beeing the N and -2 beeing the N-1
            # if the depth is 0, we use the argmax of the last hidden feature as sanity check  --> this should not bring additional information
            if hidden_features_depth == 0:
                self.feature_argmax = True
                hidden_features_depth = -1
            else:
                self.feature_argmax = False

            N = len(self.all_hidden_features[0].keys())
            layer_map = {-(i): N - i + 1 for i in range(1, N+1)}
            assert hidden_features_depth in layer_map.keys(), f"Hidden features depth {hidden_features_depth} not found in {layer_map.keys()}"
            self.features_index = layer_map[hidden_features_depth]
            self.hidden_dim = self.all_hidden_features[0][layer_map[hidden_features_depth]].shape[1]
            if self.feature_argmax:
                self.hidden_dim = 1
        self.use_hidden_features = use_hidden_features

        self.seq_len = seq_len
        self.horizon = horizon
        self.continuous_actions = continuous_actions

        N = len(self.actions)
        self.starts = [
            i for i in range(N - seq_len - horizon + 1)
            if self.episode[i] == self.episode[i + seq_len + horizon - 1]
        ]
        if idx_to_use is not None:
            self.starts = [i for i in self.starts if i in idx_to_use]
        if len(self.obs.shape) == 3:
            self.obs_dim  = self.obs.shape[1] * self.obs.shape[2]
        else:
            self.obs_dim  = self.obs.shape[1]
        if self.continuous_actions:
            self.n_actions = self.actions.shape[-1]
        else:
            self.n_actions = int(self.actions[:].max()) + 1

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, idx):
        t = self.starts[idx]
        s_seq = torch.from_numpy(self.obs[t : t + self.seq_len]).float()
        if self.continuous_actions:
            a_seq = torch.from_numpy(self.actions[t : t + self.seq_len]).float()
            a_target = torch.from_numpy(
                self.actions[t + self.seq_len : t + self.seq_len + self.horizon]
            ).float()
        else:
            a_seq = torch.from_numpy(self.actions[t : t + self.seq_len]).long()
            a_target = torch.from_numpy(
                self.actions[t + self.seq_len : t + self.seq_len + self.horizon]
            ).long()
        if self.use_hidden_features:
            h = torch.from_numpy(self.all_hidden_features[t + self.seq_len-1][self.features_index]).float() # get the hidden activation from the last observation of the sequence
            if self.feature_argmax:
                h = h.argmax(dim=-1).unsqueeze(-1)
            return s_seq, a_seq, a_target, h
        else:
            return s_seq, a_seq, a_target, torch.zeros_like(a_seq.float())

def forward_batch(predictor,s_seq, a_seq, h=None, use_sim=False, worldmodel=None, agent=None):
        if use_sim:
            init_s = s_seq.clone()
            return predictor.predict_with_simulation(init_s, a_seq, worldmodel, agent)
        else:
            return predictor(s_seq, a_seq, h)


def train_predictor(
    dataset_dir: str,
    architecture_type: str = "MLP",
    MLP_architecture: str = "64,64,64",
    seq_len: int = 1,
    horizon: int = 4,
    num_epochs: int = 10,
    batch_size: int = 128,
    lr: float = 1e-3,
    emb_dim: int = 128,
    nhead: int = 8,
    num_layers: int = 3,
    dropout: float = 0.1,
    use_sim: bool = False,
    wm_path: str = None,
    use_hidden_features: bool = False,
    hidden_features_depth: int = -2
) -> None:
    assert os.path.exists(os.path.join(dataset_dir, "transition_recording")), f"Transition recording directory not found, please first run transition_recording.py for {dataset_dir}"
    if not os.path.exists(os.path.join(dataset_dir, "sap")):
        os.makedirs(os.path.join(dataset_dir, "sap"))
    
    # create the experiment name
    if use_hidden_features:
        experiment_name = f"horizon{horizon}_seq{seq_len}_usesim{use_sim}_hiddenfeatures{hidden_features_depth}_{architecture_type}"
    else:
        experiment_name = f"horizon{horizon}_seq{seq_len}_usesim{use_sim}_{architecture_type}"
    experiment_path = os.path.join(dataset_dir, "sap", experiment_name)
    os.makedirs(experiment_path, exist_ok=True)

    # open the agent config
    with open(os.path.join(dataset_dir, "config.json"), "r") as f:
        agent_config = json.load(f)
    if "continuous_actions" in agent_config.keys():
        continuous_actions = agent_config["continuous_actions"]
    else:
        continuous_actions = False

    # open the dataset config to get the agent path
    with open(os.path.join(dataset_dir, "transition_recording", "config.json"), "r") as f:
        transition_recording_config = json.load(f)
    agent_path = transition_recording_config["agent_path"]
    dataset_dir = os.path.join(dataset_dir, "transition_recording")

    # Set up logging
    logger = setup_logging(experiment_path)
    logger.info("Starting predictor training")

    config = {
        'seq_len': seq_len,
        'horizon': horizon,
        'num_epochs': num_epochs,
        'batch_size': batch_size,
        'lr': lr,
        'emb_dim': emb_dim if architecture_type == "transformer" else None,
        'nhead': nhead if architecture_type == "transformer" else None,
        'num_layers': num_layers if architecture_type == "transformer" else None,
        'dropout': dropout,
        'use_sim': use_sim,
        'wm_path': wm_path if use_sim else None,
        'agent_path': agent_path,
        'use_hidden_features': use_hidden_features,
        'hidden_features_depth': hidden_features_depth if use_hidden_features else None,
        'architecture_type': architecture_type,
        'MLP_architecture': MLP_architecture if architecture_type == "MLP" else None,
        'continuous_actions': continuous_actions
    }
    with open(os.path.join(experiment_path, 'config.json'), 'w') as f:
        json.dump(config, f, indent=4)
    logger.info(f"Config saved to {os.path.join(experiment_path, 'config.json')}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Load datasets
    train_ds = PredictorDataset(
        os.path.join(dataset_dir, "dataset_training.h5"),
        seq_len,
        horizon,
        use_hidden_features,
        hidden_features_depth,
        continuous_actions=continuous_actions
    )
    val_ds = PredictorDataset(
        os.path.join(dataset_dir, "dataset_validation.h5"),
        seq_len,
        horizon,
        use_hidden_features,
        hidden_features_depth,
        continuous_actions=continuous_actions
    )
    test_ds = PredictorDataset(
        os.path.join(dataset_dir, "dataset_testing.h5"),
        seq_len,
        horizon,
        use_hidden_features,
        hidden_features_depth,
        continuous_actions=continuous_actions,
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=4)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=4)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=4)

    # Initialize predictor
    if architecture_type == "transformer":
        predictor = ActionPredictionTransformer(
            obs_dim   = train_ds.obs_dim,
            n_actions = train_ds.n_actions,
            emb_dim   = emb_dim,
            nhead     = nhead,
            num_layers= num_layers,
            horizon   = horizon,
            dropout   = dropout,
            hidden_dim= train_ds.hidden_dim if use_hidden_features else 256,
            continuous_actions=continuous_actions
        ).to(device)
    else:
        assert seq_len == 1, "MLP architecture is not a sequence model, so seq_len must be 1"
        assert use_sim == False, "MLP architecture does not support sim-based input"
        predictor = ActionPredictionMLP(
            MLP_architecture=MLP_architecture,
            obs_dim=train_ds.obs_dim,
            n_actions=train_ds.n_actions,
            horizon=horizon,
            feature_dim=train_ds.hidden_dim if use_hidden_features else None,
            use_features=use_hidden_features,
            continuous_actions=continuous_actions
        ).to(device)
    logger.info(f"Initialized {architecture_type} predictor with {sum(p.numel() for p in predictor.parameters())} parameters")

    cfg = PredictorConfig(
        architecture_type = architecture_type,
        obs_dim           = train_ds.obs_dim,
        n_actions         = train_ds.n_actions,
        seq_len           = seq_len,
        horizon           = horizon,
        use_hidden_features = use_hidden_features,
        hidden_dim        = train_ds.hidden_dim if use_hidden_features else 256,
        continuous_actions= continuous_actions,
        emb_dim           = (emb_dim if architecture_type == "transformer" else 0),
        nhead             = (nhead  if architecture_type == "transformer" else 0),
        num_layers        = (num_layers if architecture_type == "transformer" else 0),
        dropout           = dropout,
        MLP_architecture  = (MLP_architecture if architecture_type == "MLP" else "")
    )

    # Load world model and agent if using sim
    worldmodel = None; agent = None
    if use_sim:
        worldmodel = RNNWorldModel(train_ds.obs_dim, train_ds.n_actions).to(device)
        worldmodel.load_state_dict(torch.load(wm_path, map_location=device, weights_only=False))
        worldmodel.eval()
        agent = PPO.load(agent_path)
        logger.info("Loaded world model and agent for simulation")

    optimizer = torch.optim.Adam(predictor.parameters(), lr=lr)
    if continuous_actions:
        criterion = nn.MSELoss()
    else:
        criterion = nn.CrossEntropyLoss()

    best_val = float('inf'); best_path = os.path.join(experiment_path, 'predictor_best.ckpt')

    # Initial validation
    predictor.eval()
    val_loss = 0.0
    acc = {h: [] for h in range(horizon)}
    full_acc = []
    mean_error = {h: [] for h in range(horizon)}
    with torch.no_grad():
        for s_seq, a_seq, a_target, h in tqdm(val_loader, desc="Initial Val", disable=True):
            s_seq, a_seq, a_target, h = s_seq.to(device), a_seq.to(device), a_target.to(device), h.to(device)
            if continuous_actions:
                actions = forward_batch(predictor, s_seq, a_seq, h)
                B = actions.size(0)
            else:
                logits, actions = forward_batch(predictor, s_seq, a_seq, h)
                B = logits.size(0)
            if not continuous_actions:
                loss = criterion(logits.view(B*horizon, -1), a_target.view(-1))
            else: 
                loss = criterion(actions, a_target)
            val_loss += loss.item() * B
            if not continuous_actions:
                for h in range(horizon):
                    if len(actions.shape) != len(a_target.shape):
                        if len(a_target.shape) == 3:
                            a_target = a_target.squeeze(dim=-1)
                        assert len(actions.shape) == len(a_target.shape), "Actions and a_target have different shapes"
                        acc[h].extend((actions[:, h] == a_target[:, h]).tolist())
                    else:
                        acc[h].extend((actions[:, h] == a_target[:, h]).tolist())
                full_results = (actions == a_target.squeeze()).all(dim=1).tolist()
                full_acc.extend(full_results)
            else:
                for h in range(horizon):
                    mean_error[h].extend((actions[:, h] - a_target[:, h]).abs().mean(dim=-1).tolist())
    if not continuous_actions:
        val_loss /= len(val_loader.dataset) 
        acc = {h: sum(acc[h]) / len(acc[h]) for h in range(horizon)}
        logger.info(f"Initial Val Loss: {val_loss:.4f}; Acc: {acc}, Full Acc: {sum(full_acc) / len(full_acc):.4f}")
    else:
        val_loss /= len(val_loader.dataset)
        mean_errors_dict = {k: np.array(mean_error[k]).mean().item() for k in mean_error.keys()}
        logger.info(f"Initial Val Loss: {val_loss:.4f}; Mean Error: {mean_errors_dict}")

    # Training loop
    for epoch in range(1, num_epochs+1):
        predictor.train(); train_loss = 0
        for s_seq, a_seq, a_target, h in tqdm(train_loader, desc=f"Train Epoch {epoch}", disable=True):
            s_seq, a_seq, a_target, h = s_seq.to(device), a_seq.to(device), a_target.to(device), h.to(device)
            optimizer.zero_grad()
            if continuous_actions:
                actions = forward_batch(predictor, s_seq, a_seq, h)
                B = actions.size(0)
            else:
                logits, _ = forward_batch(predictor, s_seq, a_seq, h)
                B = logits.size(0)
            if not continuous_actions:
                loss = criterion(logits.view(B*horizon, -1), a_target.view(-1))
            else:
                loss = criterion(actions, a_target)
            loss.backward(); optimizer.step()
            train_loss += loss.item() * B
        train_loss /= len(train_loader.dataset)

        predictor.eval(); val_loss = 0
        acc = {h: [] for h in range(horizon)}
        full_acc = []
        mean_error = {h: [] for h in range(horizon)}
        with torch.no_grad():
            for s_seq, a_seq, a_target, h in tqdm(val_loader, desc=f"Val Epoch {epoch}", disable=True):
                s_seq, a_seq, a_target, h = s_seq.to(device), a_seq.to(device), a_target.to(device), h.to(device)
                if continuous_actions:
                    actions = forward_batch(predictor, s_seq, a_seq, h)
                    B = actions.size(0)
                else:
                    logits, actions = forward_batch(predictor, s_seq, a_seq, h)
                    B = logits.size(0)
                if not continuous_actions:
                    loss = criterion(logits.view(B*horizon, -1), a_target.view(-1))
                else:
                    loss = criterion(actions, a_target)
                val_loss += loss.item() * B
                if not continuous_actions:
                        for h in range(horizon):
                            if len(actions.shape) != len(a_target.shape):
                                acc[h].extend((actions[:, h] == a_target.squeeze(dim=-1)[:, h]).tolist())
                            else:
                                acc[h].extend((actions[:, h] == a_target[:, h]).tolist())
                        if len(actions.shape) != len(a_target.shape):
                            a_target = a_target.squeeze(dim=-1)
                        full_results = (actions == a_target).all(dim=1).tolist()
                        full_acc.extend(full_results)
                else:
                    for h in range(horizon):
                        mean_error[h].extend((actions[:, h] - a_target[:, h]).abs().mean(dim=-1).tolist())
        val_loss /= len(val_loader.dataset)
        if not continuous_actions:
            acc = {h: sum(acc[h]) / len(acc[h]) for h in range(horizon)}
            logger.info(f"Epoch {epoch}: Train={train_loss:.4f}, Val={val_loss:.4f}; Acc: {acc}, Full Acc: {sum(full_acc) / len(full_acc):.4f}")
        else:
            mean_errors_dict = {k: np.array(mean_error[k]).mean().item() for k in mean_error.keys()}
            full_mean_error = np.sum(list(mean_errors_dict.values())).item()
            logger.info(f"Epoch {epoch}: Train={train_loss:.4f}, Val={val_loss:.4f}; Mean Error: {mean_errors_dict}; Sum of Errors: {full_mean_error}")

        if val_loss < best_val:
            best_val = val_loss
            save_predictor_ckpt(predictor, best_path, cfg)
            logger.info(f"New best saved: {best_path}")

    # Test
    predictor, cfg, training_meta = load_predictor(best_path, device)
    predictor.eval(); test_loss = 0
    acc = {h: [] for h in range(horizon)}
    full_acc = []
    mean_error = {h: [] for h in range(horizon)}
    with torch.no_grad():
        for s_seq, a_seq, a_target, h in tqdm(val_loader, desc="Testing", disable=True):
            s_seq, a_seq, a_target, h = s_seq.to(device), a_seq.to(device), a_target.to(device), h.to(device)
            if continuous_actions:
                actions = forward_batch(predictor, s_seq, a_seq, h)
                B = actions.size(0)
            else:
                logits, actions = forward_batch(predictor, s_seq, a_seq, h)
                B = logits.size(0)
            if not continuous_actions:
                loss = criterion(logits.view(B*horizon, -1), a_target.view(-1))
            else:
                loss = criterion(actions, a_target)
            test_loss += loss.item() * B
            if not continuous_actions:
                for h in range(horizon):
                    if len(actions.shape) != len(a_target.shape):
                        acc[h].extend((actions[:, h] == a_target.squeeze(dim=-1)[:, h]).tolist())
                    else:
                        acc[h].extend((actions[:, h] == a_target[:, h]).tolist())
                    if len(actions.shape) != len(a_target.shape):
                        a_target = a_target.squeeze(dim=-1)
                    full_results = (actions == a_target).all(dim=1).tolist()
                    full_acc.extend(full_results)
            else:
                for h in range(horizon):
                    # OLD (MAE per dim):
                    # mean_error[h].extend((actions[:, h] - a_target[:, h]).abs().mean(dim=-1).tolist())

                    # NEW (L2 norm per action vector):
                    diff_vec = actions[:, h] - a_target[:, h]        # (B, d)
                    l2 = diff_vec.pow(2).sum(dim=-1).sqrt()          # (B,)
                    mean_error[h].extend(l2.tolist())
    test_loss = test_loss / len(test_loader.dataset) if len(test_loader.dataset) > 0 else 0.0
    if not continuous_actions:
        acc = {h: sum(acc[h]) / len(acc[h]) for h in range(horizon)}
        logger.info(f"Test Loss: {test_loss:.4f}; Acc: {acc}, Full Acc: {sum(full_acc) / len(full_acc):.4f}")
    else:
        mean_errors_dict = {k: np.array(mean_error[k]).mean().item() for k in mean_error.keys()}
        full_mean_error = np.sum(list(mean_errors_dict.values())).item()
        logger.info(f"Test Loss: {test_loss:.4f}; Mean Error: {mean_errors_dict}; Sum of Errors: {full_mean_error}")
    
    # additonally save the results in a json file
    if continuous_actions:
        results = {
            'test_loss': test_loss,
            'mean_error': mean_errors_dict,
            'sum_of_errors': full_mean_error,
        }
    else:
        results = {
            'test_loss': test_loss,
            'acc': acc,
            'full_acc': sum(full_acc) / len(full_acc),
        }
    with open(os.path.join(experiment_path, 'results.json'), 'w') as f:
        json.dump(results, f, indent=4)
    logger.info(f"Results saved to {os.path.join(experiment_path, 'test_results.json')}")

    logger.info(f"Best model: {best_path}")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--dataset_dir', type=str, default=None)
    p.add_argument('--group_name', type=str, default=None)
    p.add_argument('--base_path', type=str, default="forl/training/highway-fast-v0/HPC_results")
    # forecasting parameters
    p.add_argument('--seq_len',     type=int, default=1)
    p.add_argument('--horizon',     type=int, default=1)
    # general training parameters
    p.add_argument('--num_epochs',  type=int, default=10)
    p.add_argument('--batch_size',  type=int, default=128)
    p.add_argument('--lr',          type=float, default=1e-3)
    p.add_argument('--architecture_type', type=str, default="MLP", choices=["transformer", "MLP"], help='Type of architecture to use')
    # transformer architecture
    p.add_argument('--emb_dim',     type=int, default=128)
    p.add_argument('--nhead',       type=int, default=8)
    p.add_argument('--num_layers',  type=int, default=3)
    p.add_argument('--dropout',     type=float, default=0.1)
    # MLP architecture
    p.add_argument('--MLP_architecture', type=str, default="64,64,64", help='Dims of the MLP architecture')
    # auxilery input of the rl agent network
    p.add_argument('--use_hidden_features', type=bool, default=False, help='Use hidden features as auxilery input')
    p.add_argument('--hidden_features_depth', type=int, default=-2, help='Depth of the hidden features added as auxilery input')
    # simulation based approach
    p.add_argument('--use_sim',     type=bool, default=False, help='Use sim-based input')
    p.add_argument('--wmu', type=str, default=None, help='Path to world model')
    args = p.parse_args()

    dirs = resolve_group_name_dirs(args)

    def run_train_predictor(dataset_dir):
        train_predictor(
            dataset_dir=dataset_dir,
            architecture_type=args.architecture_type,
            MLP_architecture=args.MLP_architecture,
            seq_len=args.seq_len,
            horizon=args.horizon,
            num_epochs=args.num_epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            emb_dim=args.emb_dim,
            nhead=args.nhead,
            num_layers=args.num_layers,
            dropout=args.dropout,
            use_sim=args.use_sim,
            wm_path=args.wmu,
            use_hidden_features=args.use_hidden_features,
            hidden_features_depth=args.hidden_features_depth
        )
    failed_runs = []
    for dataset_dir in tqdm(dirs, desc="Training predictor"):
        try:
            run_train_predictor(dataset_dir)
        except Exception as e:
            failed_runs.append(dataset_dir)
            print(f"Failed to train predictor for {dataset_dir}: {e}")
    print(f'training finished for {len(dirs)} directories')
    print(f"Failed to train predictor for {failed_runs}")