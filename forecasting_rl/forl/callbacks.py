import os
from collections import deque
from typing import Dict as DictType, List, Tuple, Union, Any
from itertools import product

import gymnasium as gym
import numpy as np
import torch
import wandb

from stable_baselines3.common.callbacks import BaseCallback, EventCallback
from stable_baselines3.common.distributions import DiagGaussianDistribution
from stable_baselines3.common.vec_env import VecEnv, DummyVecEnv, VecMonitor, is_vecenv_wrapped

from forecasting_rl.wmu.record import generate_dataset
from forecasting_rl.sap.train import train_predictor
from forecasting_rl.wmu.train_worldmodel import train_wmu

from typing import Optional, Callable
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common import type_aliases

from forecasting_rl.forl.evaluation import forecasting_evaluate_policy


class PredictionRewardCallback(BaseCallback):
    """
    This callback addresses the delayed reward problem in the RL prediction setting.
    Prediction rewards are calculated in the environment and added to the agent's buffer.
    Incorrect predictions are directly penalized in the current step's reward.
    This callback retrieves prediction rewards from the environment's info dictionary and adds them to the buffer in the locals.
    """
    def __init__(self, verbose: int = 0, forecasting_penalty_delay: int = 0):
        super(PredictionRewardCallback, self).__init__(verbose)
        self.forecasting_penalty_delay = forecasting_penalty_delay

    def _on_step(self) -> bool:
        if self.num_timesteps < self.forecasting_penalty_delay:
            return True

        reward_buffers = self.locals['rollout_buffer'].rewards # numy array of shape (n_steps, n_envs)
        num_envs = self.training_env.num_envs
        pos = self.locals['rollout_buffer'].pos
        env_infos = self.locals['infos']

        for env_idx in range(num_envs):
            for k, pen in env_infos[env_idx]['prediction_rewards'].items():
                target_idx = pos - k
                if target_idx >= 0:
                    reward_buffers[target_idx, env_idx] += pen

        return True

class ForecastingLoggingCallback(BaseCallback):
    """
    Callback for logging forecasting-related metrics, including:
    - Total episode rewards (RL + prediction rewards)
    - RL rewards
    - Prediction rewards
    - Prediction accuracies per horizon
    - Per-episode policy entropy  <-- NEW
    """

    def __init__(self, verbose: int = 1, forecast_horizon: int = None, log_dir: str = None):
        super(ForecastingLoggingCallback, self).__init__(verbose)
        self.forecast_horizon = forecast_horizon
        self.log_dir = log_dir

        self.episode_rewards = []
        self.episode_env_rewards = []
        self.episode_prediction_rewards = []
        self.episode_entropies = []  # per-episode averaged entropy
        self.episode_prediction_metrics = []  # per-episode prediction accuracy or error per horizon
        self.episode_co2 = []
        self.episode_waiting_time = []

    def _on_training_start(self) -> None:
        """Called before the first rollout starts."""
        assert wandb.run is not None, "WandB must be initialized before training starts"

    def _init_callback(self) -> None:
        # Initialize variables
        num_envs = self.training_env.num_envs
        self.num_envs = num_envs
        self.prediction_acc_blueprint = {k: None for k in range(1, self.forecast_horizon)}
        self._reset(num_envs)

    def _reset(self, num_envs):
        self.current_rewards = [[] for _ in range(num_envs)]
        self.current_rl_rewards = [[] for _ in range(num_envs)]
        self.current_prediction_rewards = [[] for _ in range(num_envs)]
        if isinstance(self.training_env.action_space, gym.spaces.Box):
            self.current_prediction_errors = [[[] for _ in range(self.forecast_horizon)] for _ in range(num_envs)]
        else:
            self.current_prediction_accuracies = [{} for _ in range(num_envs)]
        self.prediction_accuracies = [{} for _ in range(num_envs)]  # prediciton_acc_blueprint will later be added
        self.step_counters = [0 for _ in range(num_envs)]

        self.current_entropies = [[] for _ in range(num_envs)]  # per-step entropy per env

        # traci logging
        self.co2 = [[] for _ in range(num_envs)]
        self.waiting_time = [[] for _ in range(num_envs)]

    def _reset_env(self, env_index):
        self.current_rewards[env_index] = []
        self.current_rl_rewards[env_index] = []
        self.current_prediction_rewards[env_index] = []
        if isinstance(self.training_env.action_space, gym.spaces.Box):
            self.current_prediction_errors[env_index] = [[] for _ in range(self.forecast_horizon)]
        else:
            self.current_prediction_accuracies[env_index] = {}
        self.prediction_accuracies[env_index] = {}
        self.step_counters[env_index] = 0

        self.current_entropies[env_index] = []

        # traci logging
        self.co2[env_index] = []
        self.waiting_time[env_index] = []

    def on_training_end(self) -> bool:
        if self.log_dir is not None:
            np.savez(
                os.path.join(self.log_dir, 'rewards.npz'),
                episode_rewards=self.episode_rewards,
                episode_prediction_rewards=self.episode_prediction_rewards,
                episode_env_rewards=self.episode_env_rewards,
                episode_entropies=self.episode_entropies,
                episode_co2=self.episode_co2,
                episode_waiting_time=self.episode_waiting_time,
            )
            # Save prediction metrics (accuracy or error per horizon) as pickle since dicts have varying keys
            import pickle
            with open(os.path.join(self.log_dir, 'prediction_metrics.pkl'), 'wb') as f:
                pickle.dump(self.episode_prediction_metrics, f)
        return True

    def _safe_get_obs_batch_(self):
        """
        Try to obtain the current batch of observations from SB3 locals.
        SB3 versions may expose 'new_obs' or 'observations'.
        Returns np.ndarray of shape (n_envs, *obs_shape) or None.
        """
        obs = self.locals.get('new_obs', None)
        if obs is None:
            obs = self.locals.get('observations', None)
        if obs is None:
            obs = self.locals.get('obs', None)
        return obs

    @torch.no_grad()
    def _entropy_from_obs_batch_(self, obs_batch):
        """
        Compute per-env entropy for the given batch of observations.
        Returns a 1D np.array of length n_envs with entropies (float),
        or None if something goes wrong.
        """
        device = self.model.device
        # ensure tensor [n_envs, ...]
        obs_t, _ = self.model.policy.obs_to_tensor(obs_batch)
        dist = self.model.policy.get_distribution(obs_t)
        if isinstance(dist, DiagGaussianDistribution): # for now we do not investigate the entropy of the continuous action space
            return torch.zeros(self.training_env.num_envs).detach().cpu().numpy()
        else:
            # we are onyl interested in teh entropy of the first action distribution
            dist = dist.distribution[0]
            # now get the entropy of the first action distribution [n_envs]
            ent = dist.entropy()
            return ent.detach().cpu().numpy()

    def _on_step(self) -> bool:
        rewards = self.locals['rewards']
        dones = self.locals['dones']
        infos = self.locals['infos']

        obs_batch = self._safe_get_obs_batch_()
        per_env_entropy = None
        if obs_batch is not None:
            per_env_entropy = self._entropy_from_obs_batch_(obs_batch)

        for i in range(len(dones)):
            # Update current rewards and lengths
            self.current_rewards[i].append(rewards[i])
            self.step_counters[i] += 1

            if per_env_entropy is not None:
                self.current_entropies[i].append(float(per_env_entropy[i]))

            # Update the prediction and rl rewards
            if 'prediction_rewards' in infos[i]:
                self.current_prediction_rewards[i].append(sum(infos[i]['prediction_rewards'].values()))
            if 'rl_reward' in infos[i]:
                self.current_rl_rewards[i].append(infos[i]['rl_reward'])

            # traci logging
            if 'co2_emissions' in infos[i]:
                self.co2[i].append(infos[i]['co2_emissions'])
            if 'waiting_time' in infos[i]:
                self.waiting_time[i].append(infos[i]['waiting_time'])

            if isinstance(self.training_env.action_space, gym.spaces.Box):
                if 'predictions' in infos[i]:
                    for horizon, error in infos[i]['predictions'].items():
                        self.current_prediction_errors[i][horizon].append(error)
            else:
                # Add a new timestep to the prediction accuracy
                self.prediction_accuracies[i][self.step_counters[i]] = self.prediction_acc_blueprint.copy()
                # Add the current prediction results to the prediction accuracy
                if 'predictions' in infos[i]:
                    for horizon, prediction in infos[i]['predictions'].items():
                        if self.step_counters[i] - horizon in self.prediction_accuracies[i].keys():
                            self.prediction_accuracies[i][self.step_counters[i] - horizon][horizon] = prediction

            if dones[i]:
                # Episode finished, aggregate
                episode_reward = float(sum(self.current_rewards[i]))
                prediction_reward = float(sum(self.current_prediction_rewards[i]))
                rl_reward = float(sum(self.current_rl_rewards[i]))
                co2_emissions = float(sum(self.co2[i])) if len(self.co2[i]) else 0.0
                waiting_time = float(sum(self.waiting_time[i])) if len(self.waiting_time[i]) else 0.0

                if len(self.current_entropies[i]) > 0:
                    episode_entropy = float(np.mean(self.current_entropies[i]))
                else:
                    episode_entropy = float('nan')

                if isinstance(self.training_env.action_space, gym.spaces.Box):
                    mean_prediction_errors = {
                        f'prediction_error/{h}': float(np.mean(errors)) if len(errors) else 0.0
                        for h, errors in enumerate(self.current_prediction_errors[i][1:])
                    }
                    log_data = {
                        'prediction_reward/episode_reward': episode_reward,
                        'prediction_reward/prediction_reward': prediction_reward,
                        'prediction_reward/rl_reward': rl_reward,
                        'exploration/episode_entropy': episode_entropy,
                        'traci/co2_emissions': co2_emissions,
                        'traci/waiting_time': waiting_time,
                        **mean_prediction_errors
                    }
                    self.episode_prediction_metrics.append(
                        {h: float(np.mean(errors)) if len(errors) else 0.0
                         for h, errors in enumerate(self.current_prediction_errors[i][1:])}
                    )
                else:
                    # Compute average accuracy per prediction horizon
                    prediction_accuracies = {}
                    totals = []
                    for timestep in self.prediction_accuracies[i].keys():
                        if all(self.prediction_accuracies[i][timestep].values()):
                            totals.append(1)
                        else:
                            totals.append(0)
                    total_prediction_accuracy = float(sum(totals) / len(totals)) if len(totals) else 0.0

                    for horizon in range(1, self.forecast_horizon):
                        preds = [self.prediction_accuracies[i][timestep][horizon]
                                 for timestep in self.prediction_accuracies[i].keys()]
                        preds = np.array([pred for pred in preds if pred is not None])
                        acc = float(np.mean(preds)) if preds.size > 0 else 0.0
                        prediction_accuracies[f'prediction_accuracy/{horizon}'] = acc

                    log_data = {
                        'prediction_reward/episode_reward': episode_reward,
                        'prediction_reward/prediction_reward': prediction_reward,
                        'prediction_reward/rl_reward': rl_reward,
                        'prediction_accuracy/total_prediction_accuracy': total_prediction_accuracy,
                        'exploration/episode_entropy': episode_entropy,
                        'traci/co2_emissions': co2_emissions,
                        'traci/waiting_time': waiting_time,
                        **prediction_accuracies
                    }
                    self.episode_prediction_metrics.append(
                        {f'{horizon}': prediction_accuracies.get(f'prediction_accuracy/{horizon}', 0.0)
                         for horizon in range(1, self.forecast_horizon)}
                    )

                self.episode_rewards.append(episode_reward)
                self.episode_prediction_rewards.append(prediction_reward)
                self.episode_env_rewards.append(rl_reward)
                self.episode_entropies.append(episode_entropy)
                self.episode_co2.append(co2_emissions)
                self.episode_waiting_time.append(waiting_time)

                # Log to WandB
                wandb.log(log_data)

                self._reset_env(i)

        return True

class StepCallback(BaseCallback):
    """This callback is used to set the step counter in the steps already trained during training within the environment"""
    def __init__(self, verbose: int = 0):
        super(StepCallback, self).__init__(verbose)
        self.total_rollout_steps = 0

    def _on_step(self) -> bool:
        self.total_rollout_steps += 1 * self.training_env.num_envs
        if self.total_rollout_steps % 1000 == 0:
            self.training_env.env_method('set_step_counter', self.total_rollout_steps)
            wandb.log({'total_rollout_steps': self.total_rollout_steps})
        return True


class SapTrainingCallback(BaseCallback):
    """This callback is used to iteratively create an transition dataset and tain different SAP predictors based on the current state of the agent.
        This callback has two use-cases:
        1 - Keeping the SAP predictor up to date with the current state of the agent for the downstream application task
        2 - Training the SAP predictor directly after the training of th agent finished

    """
    def __init__(self,
        experiment_dir: str,
        num_transitions_training: int,
        num_transitions_validation: int,
        num_transitions_testing: int,
        sap_architectures: List[str],
        sap_sequence_lengths: List[str],
        sap_horizons: List[int],
        frequency: Union[int, None] = None,
        verbose: int = 0):
        super().__init__(verbose=verbose)
        self.frequency = frequency
        self.experiment_dir = experiment_dir
        self.num_transitions_training = num_transitions_training
        self.num_transitions_validation = num_transitions_validation
        self.num_transitions_testing = num_transitions_testing
        self.sap_configurations = [list(p) for p in product(sap_architectures, sap_sequence_lengths, sap_horizons)]

    def _on_step(self) -> bool:
        if self.frequency is None:
            return True
        else:
            if self.n_calls % self.frequency == 0:
                # record and train the SAP predictors frequently to keep the SAP predictors up to date with the current state of the agent
                self.record_and_train_sap_predictors()
                return True
            else:
                return True

    def _on_training_end(self) -> None:
        # always record and train the SAP predictors at the end of the training
        self.record_and_train_sap_predictors()

    def record_and_train_sap_predictors(self) -> None:
        # generate the transition datasets
        generate_dataset(
            agent_path=os.path.join(self.experiment_dir, 'best_model.zip'),
            num_transitions=[self.num_transitions_training, self.num_transitions_validation, self.num_transitions_testing],
            dataset_type=["training", "validation", "testing"],
        )

        # train the different SAP predictors
        for sap_configuration in self.sap_configurations:
            architecture_type, sequence_length, horizon = sap_configuration
            # SAP (without hidden features)
            train_predictor(
                dataset_dir=self.experiment_dir,
                architecture_type=architecture_type,
                seq_len=sequence_length,
                horizon=horizon,
                num_epochs=10,
            )
            # SAP+ (with hidden features)
            train_predictor(
                dataset_dir=self.experiment_dir,
                architecture_type=architecture_type,
                seq_len=sequence_length,
                horizon=horizon,
                use_hidden_features=True,
                hidden_features_depth=-2,
                num_epochs=10,
            )

        # train the world model and evaluate forecastability
        train_wmu(
            agent_path=os.path.join(self.experiment_dir, "best_model.zip"),
            seq_len=10,
            num_epochs=10,
            batch_size=128,
            lr=1e-3,
            latent_dim=64,
            num_layers=1,
            nhead=4,
            dropout=0.1,
            model_type="transformer",
            use_hidden_features=False,
            hidden_features_depth=-2,
            test_forecasting=True,
            horizons=[1, 4, 9],
        )


class ForecastingEvalCallback(EventCallback):
    """
    Callback for evaluating an agent.

    .. warning::

      When using multiple environments, each call to  ``env.step()``
      will effectively correspond to ``n_envs`` steps.
      To account for that, you can use ``eval_freq = max(eval_freq // n_envs, 1)``

    :param eval_env: The environment used for initialization
    :param callback_on_new_best: Callback to trigger
        when there is a new best model according to the ``mean_reward``
    :param callback_after_eval: Callback to trigger after every evaluation
    :param n_eval_episodes: The number of episodes to test the agent
    :param eval_freq: Evaluate the agent every ``eval_freq`` call of the callback.
    :param log_path: Path to a folder where the evaluations (``evaluations.npz``)
        will be saved. It will be updated at each evaluation.
    :param best_model_save_path: Path to a folder where the best model
        according to performance on the eval env will be saved.
    :param deterministic: Whether the evaluation should
        use a stochastic or deterministic actions.
    :param render: Whether to render or not the environment during evaluation
    :param verbose: Verbosity level: 0 for no output, 1 for indicating information about evaluation results
    :param warn: Passed to ``evaluate_policy`` (warns if ``eval_env`` has not been
        wrapped with a Monitor wrapper)
    """

    def __init__(
        self,
        eval_env: Union[gym.Env, VecEnv],
        callback_on_new_best: Optional[BaseCallback] = None,
        callback_after_eval: Optional[BaseCallback] = None,
        n_eval_episodes: int = 5,
        eval_freq: int = 10000,
        log_path: Optional[str] = None,
        best_model_save_path: Optional[str] = None,
        deterministic: bool = True,
        render: bool = False,
        verbose: int = 1,
        warn: bool = True,
        wandb_log: bool = True,
    ):
        super().__init__(callback_after_eval, verbose=verbose)

        self.callback_on_new_best = callback_on_new_best
        if self.callback_on_new_best is not None:
            # Give access to the parent
            self.callback_on_new_best.parent = self

        self.n_eval_episodes = n_eval_episodes
        self.eval_freq = eval_freq
        self.best_mean_reward = -np.inf
        self.last_mean_reward = -np.inf
        self.deterministic = deterministic
        self.render = render
        self.warn = warn
        self.wandb_log = wandb_log
        # Convert to VecEnv for consistency
        if not isinstance(eval_env, VecEnv):
            eval_env = DummyVecEnv([lambda: eval_env])  # type: ignore[list-item, return-value]

        self.eval_env = eval_env
        self.best_model_save_path = best_model_save_path
        # Logs will be written in ``evaluations.npz``
        if log_path is not None:
            log_path = os.path.join(log_path, "evaluations")
        self.log_path = log_path
        self.evaluations_results: list[list[float]] = []
        self.evaluations_env_results: list[list[float]] = []
        self.evaluations_prediction_results: list[list[float]] = []
        self.evaluations_timesteps: list[int] = []
        self.evaluations_length: list[list[int]] = []
        # For computing success rate
        self._is_success_buffer: list[bool] = []
        self.evaluations_successes: list[list[bool]] = []

    def _init_callback(self) -> None:
        # Does not work in some corner cases, where the wrapper is not the same
        if not isinstance(self.training_env, type(self.eval_env)):
            import warnings
            warnings.warn("Training and eval env are not of the same type" f"{self.training_env} != {self.eval_env}")

        # Create folders if needed
        if self.best_model_save_path is not None:
            os.makedirs(self.best_model_save_path, exist_ok=True)
        if self.log_path is not None:
            os.makedirs(os.path.dirname(self.log_path), exist_ok=True)

        # Init callback called on new best model
        if self.callback_on_new_best is not None:
            self.callback_on_new_best.init_callback(self.model)

    def _log_success_callback(self, locals_: dict[str, Any], globals_: dict[str, Any]) -> None:
        """
        Callback passed to the  ``evaluate_policy`` function
        in order to log the success rate (when applicable),
        for instance when using HER.

        :param locals_:
        :param globals_:
        """
        info = locals_["info"]

        if locals_["done"]:
            maybe_is_success = info.get("is_success")
            if maybe_is_success is not None:
                self._is_success_buffer.append(maybe_is_success)

    def _on_step(self) -> bool:
        continue_training = True

        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            # Sync training and eval env if there is VecNormalize
            if self.model.get_vec_normalize_env() is not None:
                try:
                    from stable_baselines3.common.vec_env import sync_envs_normalization
                    sync_envs_normalization(self.training_env, self.eval_env)
                except AttributeError as e:
                    raise AssertionError(
                        "Training and eval env are not wrapped the same way, "
                        "see https://stable-baselines3.readthedocs.io/en/master/guide/callbacks.html#evalcallback "
                        "and warning above."
                    ) from e

            # Reset success rate buffer
            self._is_success_buffer = []

            episode_rewards, episode_env_rewards, episode_prediction_rewards, episode_lengths = forecasting_evaluate_policy(
                self.model,
                self.eval_env,
                n_eval_episodes=self.n_eval_episodes,
                render=self.render,
                deterministic=self.deterministic,
                return_episode_rewards=True,
                warn=self.warn,
                callback=self._log_success_callback,
            )

            if self.log_path is not None:
                assert isinstance(episode_rewards, list)
                assert isinstance(episode_env_rewards, list)
                assert isinstance(episode_prediction_rewards, list)
                assert isinstance(episode_lengths, list)
                self.evaluations_timesteps.append(self.num_timesteps)
                self.evaluations_results.append(episode_rewards)
                self.evaluations_env_results.append(episode_env_rewards)
                self.evaluations_prediction_results.append(episode_prediction_rewards)
                self.evaluations_length.append(episode_lengths)

                kwargs = {}
                # Save success log if present
                if len(self._is_success_buffer) > 0:
                    self.evaluations_successes.append(self._is_success_buffer)
                    kwargs = dict(successes=self.evaluations_successes)

                np.savez(
                    self.log_path,
                    timesteps=self.evaluations_timesteps,
                    results=self.evaluations_results,
                    env_results=self.evaluations_env_results,
                    prediction_results=self.evaluations_prediction_results,
                    ep_lengths=self.evaluations_length,
                    **kwargs,  # type: ignore[arg-type]
                )

            mean_reward, mean_env_reward, mean_prediction_reward, std_reward, std_env_reward, std_prediction_reward = np.mean(episode_rewards), np.mean(episode_env_rewards), np.mean(episode_prediction_rewards), np.std(episode_rewards), np.std(episode_env_rewards), np.std(episode_prediction_rewards)
            mean_ep_length, std_ep_length = np.mean(episode_lengths), np.std(episode_lengths)
            self.last_mean_reward = float(mean_reward)

            if self.verbose >= 1:
                print(f"Eval num_timesteps={self.num_timesteps}, " f"episode_reward={mean_reward:.2f} +/- {std_reward:.2f} episode_env_reward={mean_env_reward:.2f} +/- {std_env_reward:.2f} episode_prediction_reward={mean_prediction_reward:.2f} +/- {std_prediction_reward:.2f}")
                print(f"Episode length: {mean_ep_length:.2f} +/- {std_ep_length:.2f}")
            # Add to current Logger
            self.logger.record("eval/mean_reward", float(mean_reward))
            self.logger.record("eval/mean_env_reward", float(mean_env_reward))
            self.logger.record("eval/mean_prediction_reward", float(mean_prediction_reward))
            self.logger.record("eval/mean_ep_length", mean_ep_length)

            # log additionally to wandb
            if self.wandb_log:
                wandb.log({
                    "eval/mean_reward": mean_reward,
                    "eval/mean_env_reward": mean_env_reward,
                    "eval/mean_prediction_reward": mean_prediction_reward,
                    "eval/std_reward": std_reward,
                    "eval/std_env_reward": std_env_reward,
                    "eval/std_prediction_reward": std_prediction_reward,
                    "eval/mean_ep_length": mean_ep_length,
                    "eval/std_ep_length": std_ep_length,
                    "step": self.num_timesteps,
                })

            if len(self._is_success_buffer) > 0:
                success_rate = np.mean(self._is_success_buffer)
                if self.verbose >= 1:
                    print(f"Success rate: {100 * success_rate:.2f}%")
                self.logger.record("eval/success_rate", success_rate)

            # Dump log so the evaluation results are printed with the correct timestep
            self.logger.record("time/total_timesteps", self.num_timesteps, exclude="tensorboard")
            self.logger.dump(self.num_timesteps)

            if mean_reward > self.best_mean_reward:
                if self.verbose >= 1:
                    print("New best mean reward!")
                if self.best_model_save_path is not None:
                    self.model.save(os.path.join(self.best_model_save_path, "best_model"))
                self.best_mean_reward = float(mean_reward)
                # Trigger callback on new best model, if needed
                if self.callback_on_new_best is not None:
                    continue_training = self.callback_on_new_best.on_step()

            # Trigger callback after every evaluation, if needed
            if self.callback is not None:
                continue_training = continue_training and self._on_event()

        return continue_training

    def update_child_locals(self, locals_: dict[str, Any]) -> None:
        """
        Update the references to the local variables.

        :param locals_: the local variables during rollout collection
        """
        if self.callback:
            self.callback.update_locals(locals_)
