import configparser
import os
import ast
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import wandb
import pandas as pd
from stable_baselines3.common.callbacks import BaseCallback
from GLOSA_gym.evaluator import Evaluator, EvaluationWriter
from GLOSA_gym.evaluator import evaluate_episode


class SaveModelCallback(BaseCallback):
    """
    Callback for saving the best model based on the training reward.

    :param check_freq: Frequency (in steps) at which to check for a new best model.
    :param log_dir: Directory where the model and Monitor logs are saved.
    :param verbose: Verbosity level.
    """

    def __init__(self, check_freq: int, log_dir: str, verbose: int = 1):
        super(SaveModelCallback, self).__init__(verbose)
        self.check_freq = check_freq
        self.last_check_time = 0
        self.log_dir = log_dir
        self.save_path = os.path.join(log_dir, "models")
        self.best_mean_reward = -np.inf

    def _init_callback(self) -> None:
        # Create directories if they don't exist
        if not os.path.exists(self.log_dir):
            os.makedirs(self.log_dir)
        if not os.path.exists(self.save_path):
            os.makedirs(self.save_path)
    
    def _on_step(self) -> bool:
        if (self.num_timesteps - self.last_check_time) >= self.check_freq:
            self.last_check_time = self.num_timesteps   
            self.model.save(os.path.join(self.save_path, f'model_{self.num_timesteps}'))
        return True


class WandbLoggingCallback(BaseCallback):
    """
    Callback for logging episodic rewards and lengths to WandB.

    :param verbose: Verbosity level.
    """

    def __init__(self, log_dir: str, verbose: int = 1, logger_save_frequeny: int = 10):
        super(WandbLoggingCallback, self).__init__(verbose)
        self.current_rewards = None
        self.current_lengths = None
        self.log_dir = log_dir  
        self.num_episodes = 0
        self.logger_save_frequeny = logger_save_frequeny
        self.episode_logger = pd.DataFrame(columns=['episode_reward', 'begin_time'])

    def _init_callback(self) -> None:
        # Initialize variables
        num_envs = self.training_env.num_envs
        self.current_rewards = [[] for _ in range(num_envs)]
        self.current_lengths = [0 for _ in range(num_envs)]
        self.current_rl_rewards = [[] for _ in range(num_envs)]
        self.individual_rewards = [{} for _ in range(num_envs)]
        self.begin_time = [[] for _ in range(num_envs)]

    def _on_step(self) -> bool:
        rewards = self.locals['rewards']
        dones = self.locals['dones']

        info = self.locals['infos']

        current_lr = self.model.learning_rate

        for i in range(len(dones)):
            self.current_rewards[i].append(rewards[i])
            self.current_lengths[i] += 1

            if 'individual_rewards' in info[i]:
                individual_rewards = info[i]['individual_rewards'] 

                for agent_type, reward_information in individual_rewards.items():
                    if agent_type not in self.individual_rewards[i]:
                        self.individual_rewards[i][agent_type] = {}
                        for key in reward_information.keys():
                            self.individual_rewards[i][agent_type][key] = 0
                    for key, value in reward_information.items():
                        self.individual_rewards[i][agent_type][key] += value

            if dones[i]:
                episode_reward = sum(self.current_rewards[i])

                episode_individual_rewards = self.individual_rewards[i]

                # log the data to wandb
                log_data = {
                    'episode_reward': episode_reward,
                    'timesteps': self.num_timesteps,
                    'learning_rate': current_lr,
                    **flatten_dict(episode_individual_rewards),
                }

                wandb.log(log_data)

                # Reset
                self.current_rewards[i] = []
                self.current_lengths[i] = 0
                self.current_rl_rewards[i] = []
                self.individual_rewards[i] = {}

                # Additionally log the data to the episode logger
                new_row = pd.DataFrame([{
                                            'episode_reward': episode_reward,
                                            }])
                self.episode_logger = pd.concat([self.episode_logger, new_row], ignore_index=True)
                self._store_logger()
                self.num_episodes += 1
        return True
    
    def _store_logger(self):
        if self.num_episodes % self.logger_save_frequeny == 0:
            self.episode_logger.to_csv(os.path.join(self.log_dir, 'episode_logger.csv'))


class PeriodicEvalCallback(BaseCallback):
    """
    Custom callback for evaluating an agent periodically during training.

    :param eval_env: The environment used for evaluation.
    :param eval_freq: How often to evaluate the model (in timesteps).
    :param eval_starttimes: List of start times for evaluation episodes.
    :param eval_v2x: List of V2X penetration rates for evaluation episodes.
    :param evaluator: An instance of the Evaluator class to handle evaluation tracking.
    :param verbose: Verbosity level.
    """

    def __init__(
        self,
        eval_env: Callable,
        eval_freq: int,
        config: configparser.ConfigParser,
        sumo_path: str,
        experiment_name: str,
        eval_starttimes: List[int],
        eval_v2x_penetrations: List[int],
        evaluator: Evaluator,
        verbose: int = 0,
        benchmark_reward: Optional[float] = None,
    ):
        super(PeriodicEvalCallback, self).__init__(verbose)
        self.config = config
        self.eval_env = eval_env
        self.sumo_path = sumo_path
        self.experiment_name = experiment_name
        self.eval_freq = eval_freq
        self.eval_starttimes = [ast.literal_eval(eval_starttimes)] if isinstance(ast.literal_eval(eval_starttimes), int) else ast.literal_eval(eval_starttimes)
        self.eval_v2x_penetrations = [ast.literal_eval(eval_v2x_penetrations)] if isinstance(ast.literal_eval(eval_v2x_penetrations), int) or isinstance(ast.literal_eval(eval_v2x_penetrations), float) else ast.literal_eval(eval_v2x_penetrations)
        self.last_eval_time = 0
        self.evaluator = evaluator,
        if isinstance(self.evaluator, tuple):
            self.evaluator = self.evaluator[0]
        self.benchmark_reward = benchmark_reward
        self.observation_type = config.get('RL-Agent', 'observation_type')
        self.random_traffic = config.getboolean('Simulation', 'random_traffic')
        self.traffic_demands = ast.literal_eval(config.get('Evaluation', 'traffic_demands'))

        # initialize the evaluation writer
        self.evaluation_writer = EvaluationWriter(os.path.dirname(self.sumo_path), config)

    def _init_callback(self) -> None:
        self._evaluate()

    def _on_step(self) -> bool:
        # Evaluate the agent every 'eval_freq' timesteps
        if (self.num_timesteps - self.last_eval_time) >= self.eval_freq:
            self.last_eval_time = self.num_timesteps
            self._evaluate()
        return True

    def _evaluate(self) -> None:
        print(f"Evaluating at {self.num_timesteps} timesteps")
        results = {}
        if self.random_traffic:
            simulation_iterator = self.traffic_demands
        else:
            simulation_iterator = self.eval_starttimes
        for iter in simulation_iterator:
            for v2x_penetration in self.eval_v2x_penetrations:
                    evaluation_summary = evaluate_episode(
                        agent = self.model,
                        config = self.config,
                        sumo_path = self.sumo_path,
                        experiment_name = self.experiment_name,
                        iter = iter,
                        v2x_penetration = v2x_penetration,
                        evaluator = self.evaluator,
                        benchmark_reward = self.benchmark_reward,
                        random_traffic = self.random_traffic
                    )
                    self.evaluation_writer.write_evaluation(
                        evaluation_summary, self.num_timesteps, (iter, v2x_penetration)
                    )
                    for key in results.keys():
                        if key in evaluation_summary:
                            results[key].append(evaluation_summary[key])
        
        prefixed_mean_results = {f"evaluation/{key}": value for key, value in results.items()}
        wandb.log(prefixed_mean_results)


class LearningRateSchedulerCallback(BaseCallback):
    """
    A callback that modifies the learning rate over time. It supports two phases:
    1) Warmup phase (linearly increasing from 0 to initial_lr)
    2) Post-warmup phase (uses cosine annealing if self.cosine_annealing is True)

    Args:
        total_timesteps (int): The total number of timesteps for training.
        warmup_steps (int): Number of steps to linearly ramp the LR from 0 to initial_lr.
                            If set to 0, warmup is skipped.
        initial_lr (float): The baseline (maximum) learning rate to reach by the end of warmup.
        cosine_annealing (bool): Whether to apply a cosine annealing schedule after warmup.
        verbose (int): The verbosity level, 0 means no output.
    """

    def __init__(self, total_timesteps, warmup_steps, initial_lr, cosine_annealing, verbose=0):
        super(LearningRateSchedulerCallback, self).__init__(verbose)
        self.total_timesteps = total_timesteps
        self.warmup_steps = warmup_steps
        self.initial_lr = initial_lr
        self.cosine_annealing = cosine_annealing

    def _on_training_start(self):
        # Initialize learning rate to 0 at the start
        self.model.learning_rate = 0

    def _on_step(self):
        current_step = self.model.num_timesteps

        # If we have a warmup phase and are still in it
        if self.warmup_steps > 0 and current_step < self.warmup_steps:
            # Linear increase from 0 to initial_lr
            lr = self.initial_lr * (current_step / self.warmup_steps)

        else:
            # Post-warmup phase
            if self.cosine_annealing:
                # Cosine annealing schedule
                # progress goes from 0 to 1 during the post-warmup phase
                if self.warmup_steps < self.total_timesteps:
                    progress = (current_step - self.warmup_steps) / (self.total_timesteps - self.warmup_steps)
                    lr = self.initial_lr * 0.5 * (1 + np.cos(np.pi * progress))
                else:
                    # Edge case: if warmup_steps >= total_timesteps, just use initial_lr
                    lr = self.initial_lr
            else:
                # If not using cosine annealing, keep the LR at initial_lr
                lr = self.initial_lr

        self.model.learning_rate = lr
        return True

class AgentPolicyUpdaterCallback(BaseCallback):
    """
    A callback that updates the policy of the of the non-learning agents in line with the learning rate of the learning agent.
    """

    def __init__(self, env, save_dir, verbose=0):
        super(AgentPolicyUpdaterCallback, self).__init__(verbose)
        self.env = env
        self.save_dir = save_dir
    
    def _init_callback(self) -> None:
        self._update_agent_policy()
    
    def _on_step(self):
        return True

    def _on_rollout_start(self):
        self._update_agent_policy()
        return True
    
    def _update_agent_policy(self):
        # Save the current policy 
        self.model.save(os.path.join(self.save_dir, 'current_model.zip'))

        # Call the load policy function within the subprocesses
        try: 
            self.env.env_method('load_policy', os.path.join(self.save_dir, 'current_model.zip'))
        except:
            self.env.unwrapped.load_policy(os.path.join(self.save_dir, 'current_model.zip'))

def flatten_dict(d):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            for sub_k, sub_v in v.items():
                out[f"{k}/{sub_k}"] = sub_v
        else:
            out[k] = v
    return out


        
