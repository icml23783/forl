from stable_baselines3 import PPO
import torch as th
import torch.nn.functional as F
import numpy as np
from stable_baselines3.common.utils import explained_variance
from gymnasium import spaces
from stable_baselines3.common.buffers import DictRolloutBuffer, RolloutBufferSamples
from stable_baselines3.common.vec_env import VecEnv
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import obs_as_tensor
from typing import Generator, Optional
from stable_baselines3.common.vec_env import VecNormalize
from stable_baselines3.common.distributions import CategoricalDistribution
from stable_baselines3.common.type_aliases import DictRolloutBufferSamples
from stable_baselines3.common.type_aliases import TensorDict
from typing import NamedTuple
from stable_baselines3.common.policies import ActorCriticPolicy, MultiInputActorCriticPolicy
import wandb
from stable_baselines3.common.distributions import DiagGaussianDistribution


class PolicyWithActionProbs(MultiInputActorCriticPolicy):
    forecast_horizon: int = 3  # default, overridden by PPOwithForecastLoss after init

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
    
    def evaluate_actions(self, obs: th.Tensor, actions: th.Tensor) -> tuple[th.Tensor, th.Tensor, th.Tensor, th.Tensor]:
        """
        Evaluate actions according to the current policy,
        given the observations.
        """
        values, log_prob, entropy = super().evaluate_actions(obs, actions)
        dist = self.get_distribution(obs)
        if isinstance(dist, DiagGaussianDistribution):
            action_probs = dist.distribution.mean
            batch_size = action_probs.shape[0]
            action_probs = action_probs.reshape(batch_size, self.forecast_horizon, -1)
        else:
            action_probs = th.stack([d.probs for d in dist.distribution], dim=1)
        return values, log_prob, entropy, action_probs

class DictRolloutBufferSamplesWithActionProbs(NamedTuple):
    observations: TensorDict
    actions: th.Tensor
    old_values: th.Tensor
    old_log_prob: th.Tensor
    advantages: th.Tensor
    returns: th.Tensor
    action_probs: th.Tensor
    forecast_gt: th.Tensor

class RolloutBufferWithActionProbs(DictRolloutBuffer):
    """
    Extend SB3's RolloutBuffer to also store the raw action logits at each step.
    """
    def __init__(
        self,
        buffer_size: int,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        device: th.device,
        gamma: float,
        gae_lambda: float,
        n_envs: int = 1,
        optimize_memory_usage: bool = False,
        forecast_horizon: int = 3,
    ):
        # Determine action dimension for logits storage
        if isinstance(action_space, spaces.MultiDiscrete):
            self._n_actions = action_space[0].n.item()
            self.forecast_horizon = action_space.nvec.shape[0]
            self.action_space = action_space
            self.continuous_action_space = False

        else:
            self.forecast_horizon = forecast_horizon
            self._n_actions = int(action_space.shape[0] / self.forecast_horizon)
            self.action_space = action_space
            self.continuous_action_space = True

        # Initialize base RolloutBuffer with matching signature
        super().__init__(
            buffer_size,
            observation_space,
            action_space,
            device,
            gae_lambda,
            gamma,
            n_envs,
        )

    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        done: bool,
        value: float,
        log_prob: float,
        action_probs: np.ndarray,
    ):
        # Store regular data
        super().add(obs, action, reward, done, value, log_prob)
        # Save the full logits for each env at current position
        self.action_probs[self.pos -1] = action_probs # self.pos is incremented in the super().add() 

    def get(  # type: ignore[override]
        self,
        batch_size: Optional[int] = None,
    ) -> Generator[DictRolloutBufferSamples, None, None]:
        assert self.full, ""
        indices = np.random.permutation(self.buffer_size * self.n_envs)
        # Prepare the data
        if not self.generator_ready:
            for key, obs in self.observations.items():
                self.observations[key] = self.swap_and_flatten(obs)

            _tensor_names = ["actions", "values", "log_probs", "advantages", "returns", "action_probs", "forecast_gt"]

            for tensor in _tensor_names:
                self.__dict__[tensor] = self.swap_and_flatten(self.__dict__[tensor])
            self.generator_ready = True

        # Return everything, don't create minibatches
        if batch_size is None:
            batch_size = self.buffer_size * self.n_envs

        start_idx = 0
        while start_idx < self.buffer_size * self.n_envs:
            yield self._get_samples(indices[start_idx : start_idx + batch_size])
            start_idx += batch_size

    def _get_samples(  # type: ignore[override]
        self,
        batch_inds: np.ndarray,
        env: Optional[VecNormalize] = None,
    ) -> DictRolloutBufferSamplesWithActionProbs:
        return DictRolloutBufferSamplesWithActionProbs(
            observations={key: self.to_torch(obs[batch_inds]) for (key, obs) in self.observations.items()},
            actions=self.to_torch(self.actions[batch_inds]),
            old_values=self.to_torch(self.values[batch_inds].flatten()),
            old_log_prob=self.to_torch(self.log_probs[batch_inds].flatten()),
            advantages=self.to_torch(self.advantages[batch_inds].flatten()),
            returns=self.to_torch(self.returns[batch_inds].flatten()),
            action_probs=self.to_torch(self.action_probs[batch_inds]),
            forecast_gt=self.to_torch(self.forecast_gt[batch_inds]),
        )
    
    def get_forecast_gt(self):
        """
        Before the training of the current rollout can start, we need to set the gt values to then compute the forecast loss.
        """
        all_actions = self.actions.copy()
        all_actions = np.transpose(all_actions, (1, 0, 2))
        for e in range(self.n_envs):
            for step in range(self.buffer_size):
                if step+self.forecast_horizon-1 < self.buffer_size:
                    if self.continuous_action_space:
                        self.forecast_gt[step, e] = all_actions[e, step+1:step+self.forecast_horizon, :self._n_actions]
                    else:
                        self.forecast_gt[step, e] = all_actions[e, step+1:step+self.forecast_horizon, 0]
                else:
                    self.forecast_gt[step, e] = np.nan


    def reset(self) -> None:
        super().reset()
        self.action_probs = th.zeros((self.buffer_size, self.n_envs, self.forecast_horizon, self._n_actions), device=self.device)
        if self.continuous_action_space:
            self.forecast_gt = np.zeros((self.buffer_size, self.n_envs, self.forecast_horizon - 1, self._n_actions), dtype=np.float32)
        else:
            self.forecast_gt = np.zeros((self.buffer_size, self.n_envs, self.forecast_horizon - 1), dtype=np.float32) # -1 since the first action will be set directly in the env


class PPOwithForecastLoss(PPO):
    """
    PPO augmented with an auxiliary forecasting loss over future logits.
    """
    def __init__(
        self,
        *args,
        forecast_loss_weight: float = 0.0,
        forecast_loss_decay: float = 0.95,
        forecast_horizon: int = 1,
        rollout_buffer_class: type = RolloutBufferWithActionProbs,
        continuous_action_space: bool = False,
        **kwargs
    ):
        rollout_buffer_kwargs = kwargs.pop("rollout_buffer_kwargs", None) or {}
        rollout_buffer_kwargs["forecast_horizon"] = forecast_horizon
        super().__init__(
            *args,
            rollout_buffer_class=rollout_buffer_class,
            rollout_buffer_kwargs=rollout_buffer_kwargs,
            **kwargs
        )
        self.forecast_loss_weight = forecast_loss_weight
        self.forecast_loss_decay = forecast_loss_decay
        self.forecast_horizon = forecast_horizon
        self.continuous_action_space = continuous_action_space
        # Propagate forecast_horizon to the policy for correct reshaping in continuous action spaces
        self.policy.forecast_horizon = forecast_horizon

        # Local logging of per-update loss components
        self.loss_history = {
            'policy_loss': [],
            'value_loss': [],
            'entropy_loss': [],
            'forecast_loss': [],
            'total_loss': [],
        }

    def compute_forecast_loss(self, forecast_gt: th.Tensor, action_probs: th.Tensor):
        """
        Cross-entropy loss between predicted soft action probabilities and the true discrete future actions.
        Assumes:
        - rollout_data.action_probs is soft probabilities, e.g., shape (batch, horizon, n_actions)
        - rollout_data.forecast_gt contains integer class indices with NaNs for invalid horizons
        """
        forecast_action_probs = action_probs[:, 1:, :]    # the first action is used as the main action in the env, all others are used for the forecast and should be compared to the gt

        # Mask out invalid targets
        mask = ~th.isnan(forecast_gt)                     # (batch, K)
        if not mask.any():
            return th.tensor(0.0, device=forecast_action_probs.device)

        # Flatten only valid entries
        valid_probs = forecast_action_probs[mask]          # (num_valid, n_actions)
        valid_gt = forecast_gt[mask].long()               # (num_valid,)

        # Cross-entropy expects logits. Since we have probabilities, we take log and use NLL:
        eps = 1e-8
        log_probs = th.log(valid_probs.clamp(min=eps))    # avoid log(0)

        forecast_loss = F.nll_loss(log_probs, valid_gt, reduction="mean")
        return forecast_loss
    
    def compute_forecast_loss_continuous(self, forecast_gt: th.Tensor, action_probs: th.Tensor):
        """
        Mean squared error loss between predicted continuous actions and the true continuous future actions.
        """
        forecasted_action_means = action_probs[:, 1:, :]    # the first action is used as the main action in the env, all others are used for the forecast and should be compared to the gt

        # Mask out invalid targets
        mask = ~th.isnan(forecast_gt)                     # (batch, L-1, d_action)
        if not mask.any():
            return th.tensor(0.0, device=forecasted_action_means.device)

        forecast_loss = F.mse_loss(forecasted_action_means[mask], forecast_gt[mask], reduction="mean")
        if th.isnan(forecast_loss):
            raise ValueError(f"Forecast loss is nan: {forecast_loss}")
        return forecast_loss

    def train(self) -> None:
        """
        Update policy using the currently gathered rollout buffer.
        """
        # Switch to train mode (this affects batch norm / dropout)
        self.policy.set_training_mode(True)
        # Update optimizer learning rate
        self._update_learning_rate(self.policy.optimizer)
        # Compute current clip range
        clip_range = self.clip_range(self._current_progress_remaining)  # type: ignore[operator]
        # Optional: clip range for the value function
        if self.clip_range_vf is not None:
            clip_range_vf = self.clip_range_vf(self._current_progress_remaining)  # type: ignore[operator]

        entropy_losses = []
        pg_losses, value_losses = [], []
        clip_fractions = []
        forecast_losses = []
        total_losses = []
        continue_training = True
        # train for n_epochs epochs
        for epoch in range(self.n_epochs):
            approx_kl_divs = []
            # Do a complete pass on the rollout buffer
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                actions = rollout_data.actions
                if isinstance(self.action_space, spaces.Discrete):
                    # Convert discrete action from float to long
                    actions = rollout_data.actions.long().flatten()

                values, log_prob, entropy, action_probs = self.policy.evaluate_actions(rollout_data.observations, actions)
                values = values.flatten()
                # Normalize advantage
                advantages = rollout_data.advantages
                # Normalization does not make sense if mini batchsize == 1, see GH issue #325
                if self.normalize_advantage and len(advantages) > 1:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                # ratio between old and new policy, should be one at the first iteration
                ratio = th.exp(log_prob - rollout_data.old_log_prob)

                # clipped surrogate loss
                policy_loss_1 = advantages * ratio
                policy_loss_2 = advantages * th.clamp(ratio, 1 - clip_range, 1 + clip_range)
                policy_loss = -th.min(policy_loss_1, policy_loss_2).mean()

                # Logging
                pg_losses.append(policy_loss.item())
                clip_fraction = th.mean((th.abs(ratio - 1) > clip_range).float()).item()
                clip_fractions.append(clip_fraction)

                if self.clip_range_vf is None:
                    # No clipping
                    values_pred = values
                else:
                    # Clip the difference between old and new value
                    # NOTE: this depends on the reward scaling
                    values_pred = rollout_data.old_values + th.clamp(
                        values - rollout_data.old_values, -clip_range_vf, clip_range_vf
                    )
                # Value loss using the TD(gae_lambda) target
                value_loss = F.mse_loss(rollout_data.returns, values_pred)
                value_losses.append(value_loss.item())

                # Entropy loss favor exploration
                if entropy is None:
                    # Approximate entropy when no analytical form
                    entropy_loss = -th.mean(-log_prob)
                else:
                    entropy_loss = -th.mean(entropy)

                entropy_losses.append(entropy_loss.item())

                # Forecast loss
                if self.continuous_action_space:
                    forecast_loss = self.compute_forecast_loss_continuous(rollout_data.forecast_gt, action_probs)
                else:
                    forecast_loss = self.compute_forecast_loss(rollout_data.forecast_gt, action_probs)
                forecast_losses.append(forecast_loss.item())
                # print(f"Forecast loss: {forecast_loss.item()}")

                loss = policy_loss + self.ent_coef * entropy_loss + self.vf_coef * value_loss + self.forecast_loss_weight * forecast_loss

                total_losses.append(loss.item())

                # Calculate approximate form of reverse KL Divergence for early stopping
                # see issue #417: https://github.com/DLR-RM/stable-baselines3/issues/417
                # and discussion in PR #419: https://github.com/DLR-RM/stable-baselines3/pull/419
                # and Schulman blog: http://joschu.net/blog/kl-approx.html
                with th.no_grad():
                    log_ratio = log_prob - rollout_data.old_log_prob
                    approx_kl_div = th.mean((th.exp(log_ratio) - 1) - log_ratio).cpu().numpy()
                    approx_kl_divs.append(approx_kl_div)

                if self.target_kl is not None and approx_kl_div > 1.5 * self.target_kl:
                    continue_training = False
                    if self.verbose >= 1:
                        print(f"Early stopping at step {epoch} due to reaching max kl: {approx_kl_div:.2f}")
                    break

                # Optimization step
                self.policy.optimizer.zero_grad()
                loss.backward()
                # Clip grad norm
                th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()

            self._n_updates += 1
            if not continue_training:
                break

        explained_var = explained_variance(self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten())

        # Logs
        self.logger.record("train/entropy_loss", np.mean(entropy_losses))
        self.logger.record("train/policy_gradient_loss", np.mean(pg_losses))
        self.logger.record("train/value_loss", np.mean(value_losses))
        self.logger.record("train/forecast_loss", np.mean(forecast_losses))
        self.logger.record("train/approx_kl", np.mean(approx_kl_divs))
        self.logger.record("train/clip_fraction", np.mean(clip_fractions))
        self.logger.record("train/loss", loss.item())
        self.logger.record("train/explained_variance", explained_var)
        if hasattr(self.policy, "log_std"):
            self.logger.record("train/std", th.exp(self.policy.log_std).mean().item())

        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/clip_range", clip_range)
        if self.clip_range_vf is not None:
            self.logger.record("train/clip_range_vf", clip_range_vf)
        

        # Local loss logging
        self.loss_history['policy_loss'].append(float(np.mean(pg_losses)))
        self.loss_history['value_loss'].append(float(np.mean(value_losses)))
        self.loss_history['entropy_loss'].append(float(np.mean(entropy_losses)))
        self.loss_history['forecast_loss'].append(float(np.mean(forecast_losses)))
        self.loss_history['total_loss'].append(float(np.mean(total_losses)))

        if wandb.run is not None:
            wandb.log(
                {
                    "forecast_loss/policy": float(np.mean(pg_losses)),
                    "forecast_loss/value": float(np.mean(value_losses)),
                    "forecast_loss/entropy": float(np.mean(entropy_losses)),
                    "forecast_loss/forecast": float(np.mean(forecast_losses)),
                    "forecast_loss/total": float(np.mean(total_losses)),
                },
            )
    
    
    def collect_rollouts(
        self,
        env: VecEnv,
        callback: BaseCallback,
        rollout_buffer: RolloutBufferWithActionProbs,
        n_rollout_steps: int,
    ) -> bool:
        """
        Collect experiences using the current policy and fill a ``RolloutBuffer``.
        The term rollout here refers to the model-free notion and should not
        be used with the concept of rollout used in model-based RL or planning.

        :param env: The training environment
        :param callback: Callback that will be called at each step
            (and at the beginning and end of the rollout)
        :param rollout_buffer: Buffer to fill with rollouts
        :param n_rollout_steps: Number of experiences to collect per environment
        :return: True if function returned with at least `n_rollout_steps`
            collected, False if callback terminated rollout prematurely.
        """
        assert self._last_obs is not None, "No previous observation was provided"
        # Switch to eval mode (this affects batch norm / dropout)
        self.policy.set_training_mode(False)

        n_steps = 0
        rollout_buffer.reset()
        # Sample new weights for the state dependent exploration
        if self.use_sde:
            self.policy.reset_noise(env.num_envs)

        callback.on_rollout_start()

        while n_steps < n_rollout_steps:
            if self.use_sde and self.sde_sample_freq > 0 and n_steps % self.sde_sample_freq == 0:
                # Sample a new noise matrix
                self.policy.reset_noise(env.num_envs)

            with th.no_grad():
                # Convert to pytorch tensor or to TensorDict
                obs_tensor = obs_as_tensor(self._last_obs, self.device)
                actions, values, log_probs = self.policy(obs_tensor)
            dist = self.policy.get_distribution(obs_tensor)
            if isinstance(dist, DiagGaussianDistribution):
                full_action_probs = dist.distribution.mean
                full_action_probs = full_action_probs.reshape(env.num_envs, self.forecast_horizon, -1)
            else:
                full_action_probs = th.stack([d.probs for d in dist.distribution], dim=1)
            actions = actions.cpu().numpy()

            # Rescale and perform action
            clipped_actions = actions

            if isinstance(self.action_space, spaces.Box):
                if self.policy.squash_output:
                    # Unscale the actions to match env bounds
                    # if they were previously squashed (scaled in [-1, 1])
                    clipped_actions = self.policy.unscale_action(clipped_actions)
                else:
                    # Otherwise, clip the actions to avoid out of bound error
                    # as we are sampling from an unbounded Gaussian distribution
                    clipped_actions = np.clip(actions, self.action_space.low, self.action_space.high)

            new_obs, rewards, dones, infos = env.step(clipped_actions)

            self.num_timesteps += env.num_envs

            # Give access to local variables
            callback.update_locals(locals())
            if not callback.on_step():
                return False

            self._update_info_buffer(infos, dones)
            n_steps += 1

            if isinstance(self.action_space, spaces.Discrete):
                # Reshape in case of discrete action
                actions = actions.reshape(-1, 1)

            # Handle timeout by bootstrapping with value function
            # see GitHub issue #633
            for idx, done in enumerate(dones):
                if (
                    done
                    and infos[idx].get("terminal_observation") is not None
                    and infos[idx].get("TimeLimit.truncated", False)
                ):
                    terminal_obs = self.policy.obs_to_tensor(infos[idx]["terminal_observation"])[0]
                    with th.no_grad():
                        terminal_value = self.policy.predict_values(terminal_obs)[0]  # type: ignore[arg-type]
                    rewards[idx] += self.gamma * terminal_value

            rollout_buffer.add(
                self._last_obs,  # type: ignore[arg-type]
                actions,
                rewards,
                self._last_episode_starts,  # type: ignore[arg-type]
                values,
                log_probs,
                full_action_probs,
            )
            self._last_obs = new_obs  # type: ignore[assignment]
            self._last_episode_starts = dones

        with th.no_grad():
            # Compute value for the last timestep
            values = self.policy.predict_values(obs_as_tensor(new_obs, self.device))  # type: ignore[arg-type]

        rollout_buffer.compute_returns_and_advantage(last_values=values, dones=dones)

        rollout_buffer.get_forecast_gt()

        callback.update_locals(locals())

        callback.on_rollout_end()

        return True