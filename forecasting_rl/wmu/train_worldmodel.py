import argparse
import json
import h5py
import torch
from torch.utils.data import Dataset, DataLoader
import os
import torch.nn as nn
from tqdm import tqdm
from stable_baselines3 import PPO
import sys
import os
from typing import List
import numpy as np
import multiprocessing


sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from forecasting_rl.wmu.models import RNNWorldModel, TransformerWorldModel
from forecasting_rl.wmu.feature_hooks import reconstruct_layer_features
from forecasting_rl.common.helpers import reconstruct_from_meta
from forecasting_rl.wmu.worldmodel_utils import setup_logging, load_wmu
from forecasting_rl.wmu.worldmodel_utils import save_checkpoint, WorldModelConfig
from forecasting_rl.wmu.worldmodel_forecasting import worldmodel_forecasting
from forecasting_rl.common.utils import resolve_group_name_dirs


class TransitionDataset(Dataset):
    def __init__(
        self,
        h5_path: str,
        seq_len: int,
        horizon: int,
        use_hidden_features: bool,
        hidden_features_depth: int,
        continuous_actions: bool = False
    ):
        f = h5py.File(h5_path, 'r')
        self.obs     = f['observations']     # shape (N, obs_dim)
        self.actions = f['actions']          # shape (N,)
        self.rewards = f['rewards']          # shape (N,)
        self.episode = f['episode']          # shape (N,)
        self.continuous_actions = continuous_actions
        # get the hidden features
        # check the hidden features and assign the correct one
        # the features are named 1-N but in the config we pass the depth with -1 beeing the N and -2 beeing the N-1
        self.all_hidden_features, self.hidden_feature_layer_indices = reconstruct_layer_features(f, prefix="features_")
        N = len(self.all_hidden_features[0].keys())
        layer_map = {-(i): N - i + 1 for i in range(1, N+1)}
        assert hidden_features_depth in layer_map.keys(), f"Hidden features depth {hidden_features_depth} not found in {layer_map.keys()}"
        self.features_index = layer_map[hidden_features_depth]
        self.hidden_dim = self.all_hidden_features[0][layer_map[hidden_features_depth]].shape[1]
        self.use_hidden_features = use_hidden_features
        
        self.seq_len = seq_len
        self.horizon = horizon
        # valid starts: ensure start and start+L are same episode
        N = len(self.actions)
        self.starts = [
            i for i in range(N - seq_len - horizon + 1)
            if self.episode[i] == self.episode[i + seq_len + horizon - 1]
        ]

        # handle the case where the obs also includes the next action prediction; in that case f also includes the meta data on how the state in strucutred --> see record.py
        if 'meta_obs' in f.keys():
            self.meta_obs = json.loads(f['meta_obs'][()].decode('utf-8'))
            self.obs_dim = self.meta_obs['base_observation'][2][0]
            self.action_predictions = f['action_predictions']
        else:
            self.meta_obs = None
            self.action_predictions = None
            if len(self.obs.shape) == 3:
                self.obs_dim = self.obs.shape[2] * self.obs.shape[1]
            else:
                self.obs_dim = self.obs.shape[1]
        if self.continuous_actions:
            self.n_actions = self.actions.shape[-1]
        else:
            self.n_actions = int(self.actions[:].max()) + 1

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, idx):
        t = self.starts[idx]
        # observations: [t .. t+L+1] → tensor (L+1, obs_dim)
        obs_seq   = torch.from_numpy(self.obs[t : t + self.seq_len + 1]).float()
        if self.meta_obs is not None:
            obs_seq = reconstruct_from_meta(obs_seq, self.meta_obs)['base_observation']
        s_seq     = obs_seq[:-1]                 # (L, obs_dim)
        s_next    = obs_seq[-1]                  # (obs_dim)
        a_seq     = torch.from_numpy(self.actions[t : t + self.seq_len])
        a_target  = torch.from_numpy( # not used for training, but for evaluation
                    self.actions[t + self.seq_len : t + self.seq_len + self.horizon]
                )
        if not self.continuous_actions:
            a_seq = a_seq.long()
            a_target = a_target.long()
        if self.action_predictions is not None:
            action_predictions = torch.from_numpy(self.action_predictions[t:t+self.seq_len][-1])
        else:
            action_predictions = torch.zeros_like(a_seq[-1])
        if self.use_hidden_features:
            h = torch.from_numpy(self.all_hidden_features[t + self.seq_len-1][self.features_index]).float()
            return s_seq, a_seq, s_next, a_target, h, action_predictions
        else:
            return s_seq, a_seq, s_next, a_target, torch.zeros_like(torch.from_numpy(self.all_hidden_features[t + self.seq_len-1][self.hidden_feature_layer_indices[self.features_index]]).float()), action_predictions


def evaluate_action_prediction(agent, s_pred, action_predictions, a_target, convert_to_forecasting_dict=False, **kwargs):
    if convert_to_forecasting_dict and kwargs["add_predictions_to_state"]:
        if kwargs["add_predictions_to_state"]:
            num_forecasts = kwargs["forecast_horizon"] - 1
            base_observation = s_pred.detach().cpu()
            pred_observations = {}
            if num_forecasts > 0:
                action_predictions = action_predictions.reshape([action_predictions.shape[0], num_forecasts, -1])
            for i in range(num_forecasts):
                pred_observations[f"observation_{i+1}"] = action_predictions[:, i].detach().cpu()
            full_observation = {'base_observation': base_observation, **pred_observations}
            if kwargs["continuous_actions"]:
                next_action_prediction = agent.predict(full_observation, deterministic=True)[0]
                next_action_prediction = next_action_prediction.reshape([next_action_prediction.shape[0], num_forecasts+1, -1])[:, 0]
                distance = np.linalg.norm(next_action_prediction - a_target.squeeze().detach().cpu().numpy(), axis=-1).tolist()
                return distance
            else:
                next_action_prediction = agent.predict(full_observation, deterministic=True)[0][:, 0] # (B,)
                return (next_action_prediction == a_target.squeeze().detach().cpu().numpy()).tolist()
    if agent.observation_space.shape != s_pred.shape:
        s_pred = s_pred.reshape(-1, *agent.observation_space.shape)
    next_action_prediction = agent.predict(s_pred.detach().cpu(), deterministic=True)[0] # (B,)
    return (next_action_prediction == a_target.squeeze(1).detach().cpu().numpy()).tolist()

def train_wmu(
    agent_path: str,
    seq_len: int,
    num_epochs: int,
    batch_size: int,
    lr: float,
    latent_dim: int,
    num_layers: int,
    nhead: int,
    dropout: float,
    model_type: str,
    use_hidden_features: bool,
    hidden_features_depth: int,
    test_forecasting: bool,
    horizons: List[int]
):
    assert os.path.exists(os.path.join(agent_path, "transition_recording")), "Transition recording directory not found, please first run transition_recording.py"
    if not os.path.exists(os.path.join(agent_path, "wmu")):
        os.makedirs(os.path.join(agent_path, "wmu"))
    if use_hidden_features:
        experiment_name = f"{model_type}_seq{seq_len}_hiddenfeatures{hidden_features_depth}"
    else:
        experiment_name = f"{model_type}_seq{seq_len}"
    experiment_path = os.path.join(agent_path, "wmu", experiment_name)
    os.makedirs(experiment_path, exist_ok=True)
    log_dir = experiment_path
    os.makedirs(log_dir, exist_ok=True)

    logger = setup_logging(log_dir)

    # save the config in human readable format
    config = {
        "agent_path": agent_path,
        "seq_len": seq_len,
        "num_epochs": num_epochs,
        "batch_size": batch_size,
        "lr": lr,
        "latent_dim": latent_dim,
        "num_layers": num_layers,
        "nhead": nhead,
        "dropout": dropout,
        "model_type": model_type,
        "use_hidden_features": use_hidden_features,
        "hidden_features_depth": hidden_features_depth,

    }
    with open(os.path.join(log_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    
    # load the agent the dataset got generated to evaluate the world model with the next predicted action
    agent = PPO.load(os.path.join(agent_path, "best_model.zip"), device='cpu') # load the agent on cpu which is faster for inference for the small models currently used

    agent_config = json.load(open(os.path.join(agent_path, "config.json")))
    agent_is_forecasting = "forecast_horizon" in agent_config
    env_is_continuous = agent_config['continuous_actions']
    config['continuous_actions'] = env_is_continuous

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Datasets & loaders
    dataset_dir = os.path.join(agent_path, 'transition_recording')
    train_ds = TransitionDataset(
        os.path.join(dataset_dir, 'dataset_training.h5'),
        seq_len=seq_len,
        horizon=1,
        use_hidden_features=use_hidden_features,
        hidden_features_depth=hidden_features_depth,
        continuous_actions=env_is_continuous
    )
    val_ds = TransitionDataset(
        os.path.join(dataset_dir, 'dataset_validation.h5'),
        seq_len=seq_len,
        horizon=1,
        use_hidden_features=use_hidden_features,
        hidden_features_depth=hidden_features_depth,
        continuous_actions=env_is_continuous
    )
    test_ds = TransitionDataset(
        os.path.join(dataset_dir, 'dataset_testing.h5'),
        seq_len=seq_len,
        horizon=1,
        use_hidden_features=use_hidden_features,
        hidden_features_depth=hidden_features_depth,
        continuous_actions=env_is_continuous
    )
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=0)

    # Model, optimizer, loss
    if model_type == "rnn":
        assert use_hidden_features == False, "RNN world model does not support hidden features"
        model = RNNWorldModel(train_ds.obs_dim, train_ds.n_actions, **config).to(device)
    elif model_type == "transformer":
        model = TransformerWorldModel(train_ds.obs_dim, train_ds.n_actions, hidden_dim=train_ds.hidden_dim, **config).to(device)
    else:
        raise ValueError(f"Invalid model type: {model_type}")
    
    logger.info(f"Model: {model_type} with {sum(p.numel() for p in model.parameters())} parameters")
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    best_val_loss = float('inf')
    best_model_path = os.path.join(log_dir, 'best_model.ckpt')

    cfg = WorldModelConfig(
        model_type=model_type,
        obs_dim=train_ds.obs_dim,
        n_actions=train_ds.n_actions,
        seq_len=seq_len,
        use_hidden_features=use_hidden_features,
        hidden_dim=train_ds.hidden_dim if use_hidden_features else 256,
        hidden_features_depth=hidden_features_depth,
        latent_dim=latent_dim,
        num_layers=num_layers,
        nhead=nhead,
        dropout=dropout,
        continuous_actions=env_is_continuous)

    # do an initial validation
    model.eval()
    val_loss = 0.0
    action_pred_evaluations = []
    with torch.no_grad():
        for s_seq, a_seq, s_next, a_target, hidden_features, action_predictions in tqdm(val_loader, desc=f"Initial Validation"):
                s_seq, a_seq, s_next, a_target, hidden_features, action_predictions = s_seq.to(device), a_seq.to(device), s_next.to(device), a_target.to(device), hidden_features.to(device), action_predictions.to(device)
                s_pred, _ = model(s_seq, a_seq, hidden_features)
                if len(s_next.shape) == 3:
                    s_next = s_next.flatten(start_dim=1)
                loss = criterion(s_pred, s_next)
                val_loss += loss.item() * s_seq.size(0) 
                action_pred_evaluations.extend(evaluate_action_prediction(agent, s_pred, action_predictions, a_target, convert_to_forecasting_dict=agent_is_forecasting, **agent_config))
    val_loss = val_loss / len(val_loader.dataset)
    if env_is_continuous:
        action_pred_evaluations = np.array(action_pred_evaluations).mean()
        logger.info(f"Initial Validation Loss: {val_loss:.4f}, Action Pred Evaluation (Mean Error): {action_pred_evaluations:.4f}")
    else:
        action_pred_evaluations = sum(action_pred_evaluations) / len(action_pred_evaluations)
        logger.info(f"Initial Validation Loss: {val_loss:.4f}, Action Pred Evaluation (Acc): {action_pred_evaluations:.4f}")

    for epoch in range(1, num_epochs+1):
        # --- Training ---
        model.train()
        train_loss = 0.0
        for s_seq, a_seq, s_next, _, hidden_features, action_predictions in tqdm(train_loader, desc=f"Epoch {epoch}/{num_epochs} [Train]"):
            s_seq, a_seq, s_next, hidden_features, action_predictions = s_seq.to(device), a_seq.to(device), s_next.to(device), hidden_features.to(device), action_predictions.to(device)
            optimizer.zero_grad()
            s_pred, _ = model(s_seq, a_seq, hidden_features)
            if len(s_next.shape) == 3:
                s_next = s_next.flatten(start_dim=1)
            loss = criterion(s_pred, s_next)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * s_seq.size(0)
        train_loss = train_loss / len(train_loader.dataset)

        # --- Validation ---
        model.eval()
        val_loss = 0.0
        action_pred_evaluations = []
        with torch.no_grad():
            for s_seq, a_seq, s_next, a_target, hidden_features, action_predictions in tqdm(val_loader, desc=f"Epoch {epoch}/{num_epochs} [Val]"):
                s_seq, a_seq, s_next, a_target, hidden_features, action_predictions = s_seq.to(device), a_seq.to(device), s_next.to(device), a_target.to(device), hidden_features.to(device), action_predictions.to(device)
                s_pred, _ = model(s_seq, a_seq, hidden_features)
                if len(s_next.shape) == 3:
                    s_next = s_next.flatten(start_dim=1)
                loss = criterion(s_pred, s_next)
                val_loss += loss.item() * s_seq.size(0)
                action_pred_evaluations.extend(evaluate_action_prediction(agent, s_pred, action_predictions, a_target, convert_to_forecasting_dict=agent_is_forecasting, **agent_config))
        if env_is_continuous:
            action_pred_evaluations = np.array(action_pred_evaluations).mean()
            logger.info(f"Epoch {epoch}/{num_epochs} | Train Loss: {train_loss:.5f} | Val Loss: {val_loss:.5f} | Val Action Pred Evaluation (Mean Error): {action_pred_evaluations:.4f}")
        else:
            action_pred_evaluations = sum(action_pred_evaluations) / len(action_pred_evaluations)
            logger.info(f"Epoch {epoch}/{num_epochs} | Train Loss: {train_loss:.5f} | Val Loss: {val_loss:.5f} | Val Action Pred Evaluation (Acc): {action_pred_evaluations:.4f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(
                model,
                path=os.path.join(log_dir, "best_model.ckpt"),
                cfg=cfg,
                training_meta={"best_val_loss": best_val_loss, "best_action_pred_evaluations": action_pred_evaluations}
            )
            logger.info(f"  -> New best model saved (val_loss={best_val_loss:.5f}, action_pred_evaluations={action_pred_evaluations:.4f})")

    # --- Testing ---
    # Load best model
    model, cfg, training_meta = load_wmu(best_model_path)
    model.eval()
    test_loss = 0.0
    action_pred_evaluations = []
    with torch.no_grad():
        for s_seq, a_seq, s_next, a_target, hidden_features, action_predictions in tqdm(test_loader, desc="Testing"):
            s_seq, a_seq, s_next, a_target, hidden_features, action_predictions = s_seq.to(device), a_seq.to(device), s_next.to(device), a_target.to(device), hidden_features.to(device), action_predictions.to(device)
            s_pred, _ = model(s_seq, a_seq, hidden_features)
            if len(s_next.shape) == 3:
                s_next = s_next.flatten(start_dim=1)
            loss = criterion(s_pred, s_next)
            test_loss += loss.item() * s_seq.size(0)
            action_pred_evaluations.extend(evaluate_action_prediction(agent, s_pred, action_predictions, a_target, convert_to_forecasting_dict=agent_is_forecasting, **agent_config))
    test_loss = test_loss / len(test_loader.dataset) if len(test_loader.dataset) > 0 else 0.0
    if env_is_continuous:
        action_pred_evaluations = np.array(action_pred_evaluations).mean()
        logger.info(f"Test Loss: {test_loss:.4f}, Action Pred Evaluation (Mean Error): {action_pred_evaluations:.4f}")
    else:
        action_pred_evaluations = sum(action_pred_evaluations) / len(action_pred_evaluations)
        logger.info(f"Test Loss: {test_loss:.4f}, Action Pred Evaluation (Acc): {action_pred_evaluations:.4f}")

    logger.info(f"Best model: {best_model_path}")

    # now run the world model forecasting for different horizons
    horizon_results = {}
    if test_forecasting:
        for horizon in tqdm(horizons, desc="Testing Forecasting"):
            avg_forecasting_accuracies, avg_complete_forecasting_result = worldmodel_forecasting(
                worldmodel_path=best_model_path,
                num_episodes=10,
                horizon=horizon,
                seed=100,
                env_id = agent_config['env_id'],
                agent_path = agent_path,
                forecast_horizon=agent_config['forecast_horizon'],
            )
            logger.info(f"Horizon {horizon} - Avg Forecasting Accuracies: {avg_forecasting_accuracies} - Avg Complete Forecasting Result: {avg_complete_forecasting_result}")
            horizon_results[horizon] = {
                "avg_forecasting_accuracies": avg_forecasting_accuracies,
                "avg_complete_forecasting_result": avg_complete_forecasting_result
            }
    # save the test result as json
    with open(os.path.join(log_dir, 'test_result.json'), 'w') as f:
        json.dump({
            "test_loss": test_loss,
            "test_action_pred_evaluations": action_pred_evaluations,
            "horizon_results": horizon_results
        }, f, indent=2)
    logger.info(f"Test result saved to {os.path.join(log_dir, 'test_result.json')}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", type=str, required=False, help="Path to the agent directory", default=None)
    parser.add_argument("--group_name", type=str, required=False, help="Group name", default=None)
    parser.add_argument("--base_path", type=str, required=False, help="Base path", default="forl/training/highway-fast-v0/HPC_results")
    # forecasting parameters
    parser.add_argument("--seq_len", type=int, required=False, help="Sequence length", default=10)
    # general training parameters
    parser.add_argument("--num_epochs", type=int, required=False, help="Number of epochs", default=3)
    parser.add_argument("--batch_size", type=int, required=False, help="Batch size", default=128)
    parser.add_argument("--learning_rate", type=float, required=False, help="Learning rate", default=0.001)
    # sequence model parameters
    parser.add_argument("--latent_dim", type=int, required=False, help="Latent dimension", default=64)
    parser.add_argument("--dropout", type=float, required=False, help="Dropout rate", default=0.1)
    # transformer parameters
    parser.add_argument("--num_layers", type=int, required=False, help="Number of layers of the LSTM", default=1)
    parser.add_argument("--nhead", type=int, required=False, help="Number of heads of the Transformer", default=4)
    parser.add_argument("--model_type", type=str, required=False, choices=["rnn", "transformer"], default="transformer")
    # auxilery input of the rl agent network
    parser.add_argument('--use_hidden_features', type=bool, default=False, help='Use hidden features as auxilery input')
    parser.add_argument('--hidden_features_depth', type=int, default=-2, help='Depth of the hidden features added as auxilery input')
    # test the world model forecasting for different horizons
    parser.add_argument('--test_forecasting', type=bool, default=True, help='Test the world model forecasting for different horizons')
    parser.add_argument('--horizon', type=int, nargs='+', default=[1, 4, 9], help='Horizons')
    args = parser.parse_args()

    dirs = resolve_group_name_dirs(args)

    def run_train_wmu(dataset_dir):
        train_wmu(
        agent_path=dataset_dir,
        seq_len=args.seq_len,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        lr=args.learning_rate,
        latent_dim=args.latent_dim,
        num_layers=args.num_layers,
        nhead=args.nhead,
        dropout=args.dropout,
        model_type=args.model_type,
        use_hidden_features=args.use_hidden_features,
        hidden_features_depth=args.hidden_features_depth,
        test_forecasting=args.test_forecasting,
        horizons=args.horizon
    )

    failed_runs = []
    for dataset_dir in tqdm(dirs, desc="Training world model"):
        try:
            run_train_wmu(dataset_dir)
            print(f"Training world model for {dataset_dir}")
            
        except Exception as e:
            failed_runs.append(dataset_dir)
            print(f"Failed to train world model for {dataset_dir}: {e}")
    print(f'training finished for {len(dirs)} directories with {len(failed_runs)} failed runs')
    print(f"Failed to train world model for {failed_runs}")
    