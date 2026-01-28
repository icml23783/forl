import ast
import configparser
import os
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd
import wandb
from stable_baselines3.common.callbacks import BaseCallback

from utilss.evaluation import EvaluationWriter, Evaluator, evaluate_episode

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

    def __init__(self, log_dir, verbose: int = 1, logger_save_frequeny=10):
        super(WandbLoggingCallback, self).__init__(verbose)
        self.current_rewards = None
        self.current_lengths = None
        self.log_dir = log_dir  
        self.num_episodes = 0
        self.logger_save_frequeny = logger_save_frequeny
        self.episode_logger = pd.DataFrame(columns=['episode_reward', 'begin_time', 'v2x_penetration'])

    def _init_callback(self) -> None:
        # Initialize variables
        num_envs = self.training_env.num_envs
        self.current_rewards = [[] for _ in range(num_envs)]
        self.current_lengths = [0 for _ in range(num_envs)]
        self.current_rl_rewards = [[] for _ in range(num_envs)]
        self.individual_rewards = [{} for _ in range(num_envs)]
        self.action_distribution = [{} for _ in range(num_envs)]
        self.begin_time = [[] for _ in range(num_envs)]
        self.v2x_penetration = [[] for _ in range(num_envs)]

    def _on_step(self) -> bool:
        rewards = self.locals['rewards']
        dones = self.locals['dones']

        info = self.locals['infos']

        current_lr = self.model.learning_rate

        for i in range(len(dones)):
            self.current_rewards[i].append(rewards[i])
            self.current_lengths[i] += 1

            individual_rewards = info[i]['individual_rewards'] 

            for key, value in individual_rewards.items():
                if key not in self.individual_rewards[i]:
                    self.individual_rewards[i][key] = 0
                self.individual_rewards[i][key] += value
            
            action = info[i]['action']

            if action not in self.action_distribution[i]:
                self.action_distribution[i][action] = 0
            self.action_distribution[i][action] += 1

            if dones[i]:
                begin_time = info[i]['begin_time']
                v2x_penetration = info[i]['v2x_penetration']
                num_vehicles = info[i]['num_vehicles']
                episode_reward = sum(self.current_rewards[i])
                episode_length = self.current_lengths[i]
                rl_reward = sum(self.current_rl_rewards[i]) if len(self.current_rl_rewards[i]) > 0 else None

                episode_individual_rewards = self.individual_rewards[i]

                relative_action_distribution = {f'action_distribution/{k}': v / sum(self.action_distribution[i].values()) for k, v in self.action_distribution[i].items()}
                
                log_data = {
                    'episode_reward': episode_reward,
                    'episode_length': episode_length,
                    'timesteps': self.num_timesteps,
                    'learning_rate': current_lr,
                    **episode_individual_rewards,
                    **relative_action_distribution,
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
                                            'begin_time': begin_time,
                                            'v2x_penetration': v2x_penetration, 
                                            'num_vehicles': num_vehicles,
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
        traffic_light: Dict[str, Dict[str, int]],
        sumo_path: str,
        experiment_name: str,
        eval_starttimes: List[int],
        eval_v2x: List[float],
        evaluator: Evaluator,
        verbose: int = 0,
        benchmark_reward: Optional[float] = None,
        pre_evaluation: bool = True,
        predictive_agent: bool = False,
    ):
        super(PeriodicEvalCallback, self).__init__(verbose)
        self.config = config
        self.eval_env = eval_env
        self.sumo_path = sumo_path
        self.experiment_name = experiment_name
        self.eval_freq = eval_freq
        eval_starttimes = ast.literal_eval(eval_starttimes)
        self.eval_starttimes = eval_starttimes
        eval_v2x = ast.literal_eval(eval_v2x)
        self.eval_v2x = eval_v2x
        self.traffic_light = traffic_light
        self.last_eval_time = 0
        self.evaluator = evaluator
        self.benchmark_reward = benchmark_reward
        self.pre_evaluation = pre_evaluation
        self.observation_type = config.get('RL-Training', 'observation_type')
        self.random_traffic = config.getboolean('simulation', 'random_traffic')
        self.traffic_demands = ast.literal_eval(config.get('evaluation', 'traffic_demands'))
        self.predictive_agent = predictive_agent

        # initialize the evaluation writer
        self.evaluation_writer = EvaluationWriter(os.path.dirname(self.sumo_path), config)

    def _init_callback(self) -> None:
        if self.pre_evaluation:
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
            for eval_v2x in self.eval_v2x:
                evaluation_summary, _, video_name = evaluate_episode(
                    agent=self.model,
                    env_class=self.eval_env,
                    config=self.config,
                    traffic_light=self.traffic_light,
                    sumo_path=self.sumo_path,
                    experiment_name=self.experiment_name,
                    random_traffic=self.random_traffic,
                    iter=iter,
                    v2x_penetration=eval_v2x,
                    evaluator=self.evaluator,
                    benchmark_reward=self.benchmark_reward,
                    predictive_agent=self.predictive_agent
                )
                self.evaluation_writer.write_evaluation(
                    evaluation_summary, self.num_timesteps, f'{iter}_{eval_v2x}', video_name=video_name
                )
                additional_infos = ['total_reward', 'rl-reward', 'prediction-reward']
                if not results:
                    results = {k: [] for k in evaluation_summary.keys() if k in additional_infos or 'mean' in k}
                for key in results.keys():
                    if key in evaluation_summary:
                        results[key].append(evaluation_summary[key])
        print('finished evaluation')
        
        mean_results = {key: np.mean(values) for key, values in results.items()}
        prefixed_mean_results = {f"evaluation/{key}": value for key, value in mean_results.items()}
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



        
