# terl_wrapper.py
import gymnasium as gym
import numpy as np
from collections import deque
import torch as th
import torch.nn as nn
import torch.distributions as D
from typing import Deque, Tuple
from stable_baselines3.common.callbacks import BaseCallback
import wandb

class MLPEncoder(nn.Module):
    def __init__(self, obs_dim: int, hid=256, out=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hid), nn.ReLU(),
            nn.Linear(hid, hid), nn.ReLU(),
            nn.Linear(hid, out),
        )
        self.out_dim = out
    def forward(self, x: th.Tensor) -> th.Tensor:
        return self.net(x)

class ActionPredictorDiscrete(nn.Module):
    def __init__(self, z_dim: int, act_dim: int, a_prev_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim*2 + a_prev_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, act_dim)
        )
    def log_prob(self, a_t_idx: th.Tensor, z_t: th.Tensor, z_tp1: th.Tensor, a_tm1_oh: th.Tensor) -> th.Tensor:
        x = th.cat([z_t, z_tp1, a_tm1_oh], dim=-1)
        logits = self.net(x)
        dist = D.Categorical(logits=logits)
        return dist.log_prob(a_t_idx.squeeze(-1))  # (B,)

class ActionPredictorGaussian(nn.Module):
    def __init__(self, z_dim: int, act_dim: int, a_prev_dim: int):
        super().__init__()
        self.mu = nn.Sequential(
            nn.Linear(z_dim*2 + a_prev_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, act_dim),
        )
        self.log_std = nn.Parameter(th.full((act_dim,), -0.5))
    def log_prob(self, a_t: th.Tensor, z_t: th.Tensor, z_tp1: th.Tensor, a_tm1: th.Tensor) -> th.Tensor:
        x = th.cat([z_t, z_tp1, a_tm1], dim=-1)
        mu = self.mu(x)
        std = th.exp(self.log_std).clamp(1e-6, 1.0)
        dist = D.Independent(D.Normal(mu, std), 1)
        return dist.log_prob(a_t)  # (B,)

# --- Simple FIFO replay for predictor training ---

class _SmallReplay:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.buf: Deque[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]] = deque(maxlen=capacity)
    def add(self, z_t, z_tp1, a_tm1, a_t, mask_valid: bool):
        self.buf.append((z_t, z_tp1, a_tm1, a_t, mask_valid))
    def sample_batch(self, batch_size: int):
        idx = np.random.randint(0, len(self.buf), size=min(batch_size, len(self.buf)))
        batch = [self.buf[i] for i in idx]
        z_t, z_tp1, a_tm1, a_t, m = zip(*batch)
        return (np.stack(z_t), np.stack(z_tp1), np.stack(a_tm1), np.stack(a_t), np.array(m, dtype=np.bool_))
    def __len__(self): return len(self.buf)

# --- The wrapper ---

class TERLPredictabilityWrapper(gym.Wrapper):
    """
    Adds r += alpha * log q(a_t | z_t, z_{t+1}, a_{t-1})
    and trains the predictor in the background.
    Works for single envs. For VecEnv, wrap each sub-env individually.
    """
    def __init__(self, env: gym.Env, alpha: float = 0.1,
                 discrete_actions: bool = False,
                 device: str = "cpu",
                 encoder: nn.Module = None,
                 predictor: nn.Module = None,
                 lr: float = 3e-4,
                 replay_size: int = 50000,
                 batch_size: int = 256,
                 update_every: int = 1,
                 grad_steps: int = 1,
                 num_epochs: int = 10):
        super().__init__(env)
        self.device = th.device(device)
        self.alpha = float(alpha)
        self.discrete = bool(discrete_actions)
        self.update_every = update_every
        self.grad_steps = grad_steps
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        obs_dim = int(np.prod(env.observation_space.shape))
        if self.discrete:
            self.act_dim = env.action_space.n
        else:
            self.act_dim = env.action_space.shape[0]

        # Modules (private to the wrapper; keep env pure elsewhere)
        self.encoder = encoder or MLPEncoder(obs_dim, out=128)
        if predictor is None:
            if self.discrete:
                self.predictor = ActionPredictorDiscrete(self.encoder.out_dim, self.act_dim, self.act_dim)
            else:
                self.predictor = ActionPredictorGaussian(self.encoder.out_dim, self.act_dim, self.act_dim)
        else:
            self.predictor = predictor

        self.encoder.to(self.device)
        self.predictor.to(self.device)
        self.optim = th.optim.Adam(list(self.encoder.parameters()) + list(self.predictor.parameters()), lr=lr)

        self.replay = _SmallReplay(replay_size)
        self._prev_action = None
        self._last_obs = None
        self._step_count = 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._last_obs = obs
        # Define a_{-1}
        if self.discrete:
            self._prev_action = 0  # index 0; can also use a learned start embedding
        else:
            self._prev_action = np.zeros(self.act_dim, dtype=np.float32)
        return obs, info

    @th.no_grad()
    def _encode(self, obs_np: np.ndarray) -> np.ndarray:
        x = th.as_tensor(obs_np.reshape(1, -1), device=self.device, dtype=th.float32)
        z = self.encoder(x)  # (1, z_dim)
        return z.cpu().numpy()[0]

    def step(self, action):
        # env transition
        next_obs, env_reward, terminated, truncated, info = self.env.step(action)

        # Build inputs
        z_t   = self._encode(self._last_obs)
        z_tp1 = self._encode(next_obs)

        if self.discrete:
            # a_t index & one-hot a_{t-1}
            a_t_idx = int(action) if np.ndim(action) == 0 else int(action[0])
            a_tm1_oh = np.zeros(self.act_dim, dtype=np.float32)
            a_tm1_oh[int(self._prev_action)] = 1.0

            # compute logq (with grad for training below, so redo without no_grad)
            zt   = th.as_tensor(z_t[None], device=self.device, dtype=th.float32)
            ztp1 = th.as_tensor(z_tp1[None], device=self.device, dtype=th.float32)
            a_tm1_oh_t = th.as_tensor(a_tm1_oh[None], device=self.device, dtype=th.float32)
            a_t_idx_t  = th.as_tensor([[a_t_idx]], device=self.device, dtype=th.long)
            logq = self.predictor.log_prob(a_t_idx_t, zt, ztp1, a_tm1_oh_t)  # (1,)
            terl_reward = float(self.alpha * logq.detach().cpu().numpy()[0])

            # store for training
            self.replay.add(z_t, z_tp1, a_tm1_oh, np.array([a_t_idx], dtype=np.int64), mask_valid=(self._step_count > 0))
        else:
            # continuous
            a_tm1 = np.array(self._prev_action, dtype=np.float32)
            a_t = np.array(action, dtype=np.float32)

            zt   = th.as_tensor(z_t[None], device=self.device, dtype=th.float32)
            ztp1 = th.as_tensor(z_tp1[None], device=self.device, dtype=th.float32)
            a_tm1_t = th.as_tensor(a_tm1[None], device=self.device, dtype=th.float32)
            a_t_t   = th.as_tensor(a_t[None], device=self.device, dtype=th.float32)
            logq = self.predictor.log_prob(a_t_t, zt, ztp1, a_tm1_t)
            terl_reward = float(self.alpha * logq.detach().cpu().numpy()[0])

            self.replay.add(z_t, z_tp1, a_tm1, a_t, mask_valid=(self._step_count > 0))

        # shaped reward
        shaped_reward = env_reward + terl_reward
        info = dict(info)  # copy
        info["terl/logq"] = float(logq.detach().cpu().numpy())
        info["terl/terl_reward"] = terl_reward
        info["terl/rl_reward"] = env_reward
        info["terl/total_reward"] = shaped_reward

        # train predictor periodically
        self._step_count += 1
        if (self._step_count % self.update_every) == 0 and len(self.replay) >= self.batch_size:
            pred_loss = self._train_predictor(self.grad_steps)
            info["terl_loss/pred_loss"] = pred_loss

        # update history
        self._last_obs = next_obs
        self._prev_action = action

        return next_obs, shaped_reward, terminated, truncated, info

    def _train_predictor(self, grad_steps: int) -> float:
        self.predictor.train(); self.encoder.train()
        total = 0.0
        for _ in range(grad_steps):
            z_t, z_tp1, a_tm1, a_t, mask = self.replay.sample_batch(self.batch_size)
            z_t   = th.as_tensor(z_t, device=self.device, dtype=th.float32)
            z_tp1 = th.as_tensor(z_tp1, device=self.device, dtype=th.float32)
            mask  = th.as_tensor(mask, device=self.device, dtype=th.bool)

            if self.discrete:
                a_tm1_oh = th.as_tensor(a_tm1, device=self.device, dtype=th.float32)
                a_t_idx  = th.as_tensor(a_t,   device=self.device, dtype=th.long)
                logp = self.predictor.log_prob(a_t_idx, z_t, z_tp1, a_tm1_oh)
            else:
                a_tm1_t = th.as_tensor(a_tm1, device=self.device, dtype=th.float32)
                a_t_t   = th.as_tensor(a_t,   device=self.device, dtype=th.float32)
                logp = self.predictor.log_prob(a_t_t, z_t, z_tp1, a_tm1_t)

            # mask out episode starts (no a_{t-1})
            if mask.any():
                logp = logp[mask]

            loss = -(logp.mean())
            self.optim.zero_grad(set_to_none=True)
            loss.backward()
            th.nn.utils.clip_grad_norm_(list(self.encoder.parameters()) + list(self.predictor.parameters()), 5.0)
            self.optim.step()
            total += float(loss.detach().cpu().numpy())
        self.predictor.eval(); self.encoder.eval()
        return total / max(1, grad_steps)



class TerlLoggingCallback(BaseCallback):
    """
    Callback for logging TERL-related metrics, including:
    - Total episode rewards
    - RL rewards
    - TERL rewards
    - TERL logq
    - TERL predictor loss (if available)

    :param verbose: Verbosity level for logging output
    """

    def __init__(self, verbose: int = 1):
        super(TerlLoggingCallback, self).__init__(verbose)

    def _on_training_start(self) -> None:
        """Called before the first rollout starts."""
        assert wandb.run is not None, "WandB must be initialized before training starts"

    def _init_callback(self) -> None:
        # Initialize variables
        num_envs = self.training_env.num_envs
        self.num_envs = num_envs
        self._reset(num_envs)

    def _reset(self, num_envs):
        self.current_rewards = [[] for _ in range(num_envs)]
        self.current_rl_rewards = [[] for _ in range(num_envs)]
        self.current_total_rewards = [[] for _ in range(num_envs)]
        self.current_terl_rewards = [[] for _ in range(num_envs)]
        self.current_terl_logqs = [[] for _ in range(num_envs)]
        self.current_terl_pred_losses = [[] for _ in range(num_envs)]
        self.step_counters = [0 for _ in range(num_envs)]

    def _reset_env(self, env_index):
        self.current_rewards[env_index] = []
        self.current_rl_rewards[env_index] = []
        self.current_total_rewards[env_index] = []
        self.current_terl_rewards[env_index] = []
        self.current_terl_logqs[env_index] = []
        self.current_terl_pred_losses[env_index] = []
        self.step_counters[env_index] = 0

    def _on_step(self) -> bool:
        # Access local variables from the algorithm
        rewards = self.locals['rewards']
        dones = self.locals['dones']
        infos = self.locals['infos']

        for i in range(len(dones)):
            self.current_rewards[i].append(rewards[i])
            self.step_counters[i] += 1

            # RL reward (if present)
            if 'terl/rl_reward' in infos[i]:
                self.current_rl_rewards[i].append(infos[i]['terl/rl_reward'])

            if 'terl/total_reward' in infos[i]:
                self.current_total_rewards[i].append(infos[i]['terl/total_reward'])
            

            # TERL reward
            if 'terl/terl_reward' in infos[i]:
                self.current_terl_rewards[i].append(infos[i]['terl/terl_reward'])
            # TERL logq
            if 'terl/logq' in infos[i]:
                self.current_terl_logqs[i].append(infos[i]['terl/logq'])
            # TERL predictor loss (may not be present every step)
            if 'terl_loss/pred_loss' in infos[i]:
                self.current_terl_pred_losses[i].append(infos[i]['terl_loss/pred_loss'])

            if dones[i]:
                # Episode finished, log to WandB
                episode_reward = sum(self.current_rewards[i])
                rl_reward = sum(self.current_rl_rewards[i])
                total_reward = sum(self.current_total_rewards[i])
                terl_reward = sum(self.current_terl_rewards[i]) if self.current_terl_rewards[i] else 0.0
                mean_terl_logq = np.mean(self.current_terl_logqs[i]) if self.current_terl_logqs[i] else 0.0
                mean_terl_pred_loss = np.mean(self.current_terl_pred_losses[i]) if self.current_terl_pred_losses[i] else None

                log_data = {
                    'terl/episode_reward': episode_reward,
                    'terl/terl_reward': terl_reward,
                    'terl/logq': mean_terl_logq,
                    'terl/rl_reward': rl_reward,
                    'terl/total_reward': total_reward,
                }
                if mean_terl_pred_loss is not None:
                    log_data['terl/pred_loss'] = mean_terl_pred_loss


                wandb.log(log_data)
                self._reset_env(i)

        return True
