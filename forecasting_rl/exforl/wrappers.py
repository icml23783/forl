import gymnasium as gym
import numpy as np
import torch as th
import torch.nn as nn
import torch.distributions as D
from typing import Deque, Dict as DictType, List, Optional, Tuple, Union
from collections import deque
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
import os
import logging
from tqdm import tqdm
from sap.models import ActionPredictionMLP, save_predictor_ckpt, load_predictor

logger = logging.getLogger('training')


class MLPEncoder(nn.Module):
    """Simple MLP encoder that maps observations to a latent representation."""

    def __init__(self, in_dim: int, hid: int = 256, out: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid), nn.ReLU(),
            nn.Linear(hid, hid), nn.ReLU(),
            nn.Linear(hid, out),
        )
        self.out_dim = out

    def forward(self, x: th.Tensor) -> th.Tensor:
        return self.net(x)


class MultiStepDiscretePredictor(nn.Module):
    """
    Predicts logits for H future actions from (z_t, a_t_onehot).
    Outputs shape: (B, H, A)
    """
    def __init__(self, z_dim: int, act_dim: int, num_forecasts: int, hid: int = 256):
        super().__init__()
        self.num_forecasts = num_forecasts   # here num_forecasts = horizon-1
        self.act_dim = act_dim
        self.backbone = nn.Sequential(
            nn.Linear(z_dim + act_dim, hid), nn.ReLU(),
            nn.Linear(hid, hid), nn.ReLU(),
            nn.Linear(hid, self.num_forecasts * act_dim),
        )

    def forward(self, z: th.Tensor, a_idx: th.Tensor) -> th.Tensor:
        """
        Args:
            z: Latent state tensor of shape (B, z_dim).
            a_idx: Action index tensor of shape (B,).

        Returns:
            Logits tensor of shape (B, H, A).
        """
        a_onehot = F.one_hot(a_idx.long(), self.act_dim).float()
        x = th.cat([z, a_onehot], dim=-1)
        logits = self.backbone(x)                                # (B, H*A)
        logits = logits.view(logits.shape[0], self.num_forecasts, self.act_dim)  # (B, H, A)
        return logits

    def log_prob_for_offset(self, target_a_idx: th.Tensor, z: th.Tensor, a_idx: th.Tensor, k: int) -> th.Tensor:
        assert 1 <= k <= self.num_forecasts
        logits = self.forward(z, a_idx)[:, k-1, :]          # (B, A)
        dist = D.Categorical(logits=logits)
        return dist.log_prob(target_a_idx.squeeze(-1))


class DataBuffer:
    """
    Holds last H inputs for delayed supervised labels.
    Each entry: (obs_t, action_t).
    Targets are the next H actions: (a_{t+1}, ..., a_{t+H}).
    """
    def __init__(self, num_forecasts: int):
        self.num_forecasts = num_forecasts
        self.data: DictType[Tuple[int, int], dict] = {}

    def push(self, obs: np.ndarray, action: int, time_step: int, episode_num: int) -> None:
        self.data[(time_step, episode_num)] = {"obs": obs, "action": int(action)}

    def generate_data_for_training(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Generate training data from the buffer and clear it.

        Returns:
            Tuple of (observations, actions, target_actions) arrays.
        """
        obs_data, action_data, target_action_data = [], [], []

        for (time_step, episode_num), entry in self.data.items():
            obs = entry["obs"]
            act = entry["action"]
            targets = []

            for k in range(self.num_forecasts):
                if (time_step + k + 1, episode_num) in self.data:
                    targets.append(self.data[(time_step + k + 1, episode_num)]["action"])

            if len(targets) == self.num_forecasts:
                obs_data.append(obs)
                action_data.append(act)
                target_action_data.append(targets)

        self.data = {}
        return (
            np.array(obs_data),
            np.array(action_data),
            np.array(target_action_data)
        )


class ForecastingDataset(Dataset):
    """PyTorch Dataset for forecasting training data."""

    def __init__(self, obs: np.ndarray, actions: np.ndarray, target_actions: np.ndarray):
        self.obs = th.as_tensor(obs, dtype=th.float32)
        self.actions = th.as_tensor(actions, dtype=th.long)
        self.targets = th.as_tensor(target_actions, dtype=th.long)  # (B, H)

    def __len__(self) -> int:
        return len(self.obs)

    def __getitem__(self, idx: int) -> Tuple[th.Tensor, th.Tensor, th.Tensor]:
        return self.obs[idx], self.actions[idx], self.targets[idx]


def make_dataloader(
    obs: np.ndarray,
    actions: np.ndarray,
    targets: np.ndarray,
    batch_size: int = 64,
    shuffle: bool = True,
    num_workers: int = 0,
) -> DataLoader:
    """Create a DataLoader from observation, action, and target arrays."""
    dataset = ForecastingDataset(obs, actions, targets)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)


class ExternalForecasterWrapper(gym.Wrapper):
    """
    Wrapper that trains a separate action prediction model during rollouts.

    The predictor is trained via supervised learning on collected transitions,
    while the RL policy optimizes with forecast-based reward shaping. Supports
    both discrete and continuous action spaces.

    Args:
        env: The environment to wrap.
        forecast_horizon: Number of future timesteps to predict.
        experiment_dir: Directory for saving predictor checkpoints.
        forecasting_penalty: Base penalty for incorrect predictions.
        forecasting_penalty_decay: Exponential decay factor for the penalty over horizon steps.
        add_predictions_to_state: Whether to augment observations with predictions.
        direct_penalty: Whether to directly shape rewards with forecast penalties.
        device: Torch device for the predictor model.
        predictor_lr: Learning rate for the predictor optimizer.
        train_every: Number of buffer entries before triggering predictor training.
        num_epochs: Number of training epochs per predictor update.
        batch_size: Batch size for predictor training.
        predictor_addpredictions_to_state: Whether to feed predictions as input to the predictor.
        test: If True, disables predictor training (inference-only mode).
        pre_trained_predictor_path: Optional path to a pre-trained predictor checkpoint.
    """
    def __init__(
        self,
        env: gym.Env,
        forecast_horizon: int,
        experiment_dir: Optional[str],
        forecasting_penalty: float = 0.0,
        forecasting_penalty_decay: float = 1.0,
        add_predictions_to_state: bool = True,
        direct_penalty: bool = False,
        device: str = "cpu",
        predictor_lr: float = 3e-4,
        train_every: int = 1,
        num_epochs: int = 1,
        batch_size: int = 64,
        predictor_addpredictions_to_state: bool = True,
        test: bool = False,
        pre_trained_predictor_path: Optional[str] = None,
    ):
        super().__init__(env)
        self.experiment_dir = experiment_dir
        self.test = test
        # predictor forecasts next H-1 actions
        self.num_forecasts = int(forecast_horizon) - 1
        self.forecasting_penalty = float(forecasting_penalty)
        self.forecasting_penalty_decay = float(forecasting_penalty_decay)
        self.add_predictions_to_state = bool(add_predictions_to_state)
        self.direct_penalty = bool(direct_penalty)
        self.predictor_addpredictions_to_state = bool(predictor_addpredictions_to_state)

        self.device = th.device(device)
        self.train_every = int(train_every)
        self.num_epochs = int(num_epochs)
        self.batch_size = int(batch_size)

        obs_dim = int(np.prod(self.env.observation_space.shape))
        if self.predictor_addpredictions_to_state:
            obs_dim += self.num_forecasts

        self.discrete = isinstance(self.env.action_space, gym.spaces.Discrete)
        if self.discrete:
            self.act_dim = self.env.action_space.n
        else:
            self.act_dim = int(np.prod(self.env.action_space.shape))

        if pre_trained_predictor_path is None:
            self.predictor = ActionPredictionMLP(
                MLP_architecture="256,256",
                obs_dim=obs_dim,
                n_actions=self.act_dim,
                horizon=self.num_forecasts,
                continuous_actions=not self.discrete
            ).to(self.device)
            self.predictor_cfg = {
                "MLP_architecture": "256,256",
                "obs_dim": obs_dim,
                "n_actions": self.act_dim,
                "horizon": self.num_forecasts,
                "continuous_actions": not self.discrete,
                "feature_dim": None,
                "use_features": False,
                "architecture_type": "MLP",
            }
        else:
            self.predictor, self.predictor_cfg, _ = load_predictor(pre_trained_predictor_path)
        self.optim = th.optim.Adam(list(self.predictor.parameters()), lr=predictor_lr)

        self.buffer = DataBuffer(self.num_forecasts)
        self.episode_num = 0
        self.episode_step = 0
        self.old_prediction_set: Deque[Optional[np.ndarray]] = deque(
            [None for _ in range(self.num_forecasts)], maxlen=self.num_forecasts
        )

        if self.add_predictions_to_state:
            self.observation_space = self._adapt_observation_space(self.env.observation_space)
        else:
            from gymnasium import spaces
            self.observation_space = spaces.Dict({'base_observation': self.env.observation_space})

        self._last_obs: Optional[np.ndarray] = None
        self._prev_action = None

    def train_predictor(self) -> Optional[float]:
        """Train the predictor model on the collected buffer data.

        Returns:
            The final training loss, or None if no data was available.
        """
        if self.test:
            return 0.0
        logger.info(f'Training predictor on {len(self.buffer.data)} transitions for {self.num_epochs} epochs')
        obs_data, action_data, target_action_data = self.buffer.generate_data_for_training()
        if len(obs_data) == 0:
            return None
        dataloader = make_dataloader(obs_data, action_data, target_action_data,
                                     batch_size=self.batch_size, shuffle=True, num_workers=0)
        self.predictor.train()
        total_loss = 0.0
        for epoch in tqdm(range(self.num_epochs)):
            epoch_loss = 0.0
            for obs, action, target_action in dataloader:
                obs = obs.to(self.device)
                action = action.to(self.device)
                target_action = target_action.to(self.device)   # (B, H) or (B, H, A) for continuous
                self.optim.zero_grad()
                if self.discrete:
                    logits, _ = self.predictor(obs, action)            # (B, H, A)
                    logits = logits.reshape(-1, self.act_dim)       # (B*H, A)
                    target_action = target_action.reshape(-1)       # (B*H,)
                    loss = F.cross_entropy(logits, target_action)
                else:
                    preds = self.predictor(obs, action)             # (B, H, A)
                    loss = F.mse_loss(preds, target_action)
                loss.backward()
                self.optim.step()
                epoch_loss += loss.item()

            logger.info(f'Epoch {epoch+1}/{self.num_epochs} | Loss: {epoch_loss:.4f}')
            total_loss = epoch_loss
        save_predictor_ckpt(self.predictor, os.path.join(self.experiment_dir, "current_predictor.pkl"), self.predictor_cfg)
        self.predictor.eval()
        return total_loss

    def _adapt_observation_space(self, observation_space: gym.Space) -> gym.spaces.Dict:
        """Adapt the observation space by adding prediction slots.

        Args:
            observation_space: The base observation space from the environment.

        Returns:
            A Dict observation space with base_observation and prediction entries.
        """
        from gymnasium import spaces
        new = {}
        for i in range(1, self.num_forecasts + 1):
            if self.discrete:
                new[f"observation_{i}"] = spaces.Box(
                    low=0, high=np.inf, shape=(1,), dtype=np.int64
                )
            else:
                new[f"observation_{i}"] = spaces.Box(
                    low=-np.inf, high=np.inf, shape=(self.act_dim,), dtype=np.float32
                )
        new["base_observation"] = observation_space
        return spaces.Dict(new)

    def reset(self, **kwargs) -> Tuple[dict, dict]:
        """Reset the environment and internal state.

        Returns:
            Tuple of (observation, info) following Gymnasium API.
        """
        obs, info = self.env.reset(**kwargs)
        self._last_obs = np.concatenate([obs, np.zeros(self.num_forecasts)]) if self.predictor_addpredictions_to_state else obs
        self._prev_action = 0  # dummy start action
        self.old_prediction_set = deque([None for _ in range(self.num_forecasts)], maxlen=self.num_forecasts)
        self.episode_step = 0
        self.episode_num += 1
        return self._format_obs(obs, curr_predictions=None), info

    def _format_obs(self, base_obs: np.ndarray, curr_predictions: Optional[Union[th.Tensor, np.ndarray]]) -> dict:
        """Format observation into a dict, optionally augmenting with predictions.

        Args:
            base_obs: The raw environment observation.
            curr_predictions: Current predictor outputs, or None.

        Returns:
            Dict observation with base_observation and optional prediction entries.
        """
        if isinstance(curr_predictions, th.Tensor):
            curr_predictions = curr_predictions.detach().cpu().numpy().squeeze()
        elif isinstance(curr_predictions, np.ndarray):
            curr_predictions = curr_predictions.squeeze()
        result = {"base_observation": base_obs}
        if self.add_predictions_to_state:
            for i in range(1, self.num_forecasts + 1):
                if curr_predictions is None:
                    if self.discrete:
                        result[f"observation_{i}"] = np.zeros((1,), dtype=np.int64)
                    else:
                        result[f"observation_{i}"] = np.zeros((self.act_dim,), dtype=np.float32)
                else:
                    if self.discrete:
                        result[f"observation_{i}"] = np.array([curr_predictions[i-1]], dtype=np.int64)
                    else:
                        result[f"observation_{i}"] = np.asarray(curr_predictions[i-1], dtype=np.float32)
        return result

    def step(self, action) -> Tuple[dict, float, bool, bool, dict]:
        """Execute one environment step with external forecaster prediction and reward shaping.

        Args:
            action: The action to execute in the environment.

        Returns:
            Tuple of (observation, reward, terminated, truncated, info) following Gymnasium API.
        """
        # 1) predictor step
        obs_tensor = th.as_tensor(self._last_obs, dtype=th.float32).to(self.device).unsqueeze(0).unsqueeze(0)
        if self.discrete:
            act_tensor = th.as_tensor(action, dtype=th.long).to(self.device).unsqueeze(0).unsqueeze(0)
            preds_t, preds_indices = self.predictor(obs_tensor, act_tensor)  # (1, H, A)
        else:
            act_tensor = th.as_tensor(action, dtype=th.float32).to(self.device).unsqueeze(0).unsqueeze(0)
            preds_t = self.predictor(obs_tensor, act_tensor)  # (1, H, A)
            preds_indices = preds_t  # continuous: logits are the predictions
        preds_t = preds_t.squeeze(0)
        preds_indices = preds_indices.squeeze(0)

        # 2) env step
        next_obs, reward, terminated, truncated, info = self.env.step(action)

        # 2b) compare current action with old predictions
        if self.discrete:
            prediction_rewards, predictions_flags = self._get_prediction_reward_discrete(action)
        else:
            prediction_rewards, predictions_flags = self._get_prediction_reward_continuous(action)

        forecast_penalty = sum(prediction_rewards.values())
        shaped_reward = reward + forecast_penalty if self.direct_penalty else reward

        # 3) push into buffer
        self.buffer.push(self._last_obs, int(action) if self.discrete else action, self.episode_step, self.episode_num)
        if len(self.buffer.data) >= self.train_every:
            self.train_predictor()

        # 4) update info
        preds_indices = preds_indices.cpu().numpy()
        if preds_indices.ndim > 1 and preds_indices.shape[0] == 1:
            preds_indices = preds_indices[0]

        info = dict(info)
        info['rl_reward'] = reward
        info['forecast_penalty'] = forecast_penalty
        info['prediction_rewards'] = prediction_rewards
        info['predictions'] = predictions_flags
        info['predicted_actions'] = preds_indices
        info['external_predicted_actions'] = preds_indices
        info['total_reward'] = shaped_reward

        next_obs_formatted = self._format_obs(
            next_obs, curr_predictions=preds_indices if self.add_predictions_to_state else None
        )

        # 5) update state
        self.old_prediction_set.appendleft(preds_indices)
        self._last_obs = np.concatenate([next_obs, np.array(preds_indices)]) if self.predictor_addpredictions_to_state else next_obs
        self._prev_action = action
        self.episode_step += 1
        return next_obs_formatted, shaped_reward, terminated, truncated, info

    def _get_prediction_reward_discrete(self, action) -> Tuple[DictType[int, float], DictType[int, bool]]:
        """Calculate prediction rewards for discrete actions.

        Compares the current action against past predictions stored in old_prediction_set.
        Correct predictions yield 0 reward; incorrect ones incur a decayed penalty.

        Args:
            action: The current discrete action taken.

        Returns:
            Tuple of (prediction_rewards, prediction_flags) dicts keyed by horizon offset.
        """
        prediction_rewards: DictType[int, float] = {}
        predictions_flags: DictType[int, bool] = {}
        curr_a = int(action)
        for index, prev_seq in enumerate(self.old_prediction_set):
            if prev_seq is None:
                continue
            pred = int(prev_seq[index])
            ok = (pred == curr_a)
            predictions_flags[index+1] = ok
            prediction_rewards[index+1] = 0.0 if ok else self.forecasting_penalty * (self.forecasting_penalty_decay ** index)
        return prediction_rewards, predictions_flags

    def _get_prediction_reward_continuous(self, action) -> Tuple[DictType[int, float], DictType[int, float]]:
        """Calculate prediction rewards for continuous actions.

        Uses Euclidean distance between the predicted and actual actions,
        scaled by the forecasting penalty and decay factor.

        Args:
            action: The current continuous action taken.

        Returns:
            Tuple of (prediction_rewards, prediction_errors) dicts keyed by horizon offset.
        """
        prediction_rewards: DictType[int, float] = {}
        prediction_errors: DictType[int, float] = {}
        curr_a = np.asarray(action, dtype=np.float32)
        for index, prev_seq in enumerate(self.old_prediction_set):
            if prev_seq is None:
                continue
            predicted = np.asarray(prev_seq[index], dtype=np.float32)
            euclidean_distance = float(np.linalg.norm(curr_a - predicted))
            prediction_errors[index+1] = euclidean_distance
            prediction_rewards[index+1] = euclidean_distance * self.forecasting_penalty * (self.forecasting_penalty_decay ** index)
        return prediction_rewards, prediction_errors
