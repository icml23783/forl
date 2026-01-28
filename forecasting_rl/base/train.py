"""
This file trains a baseline RL agent (no forecasting) on a chosen Gym environment.
Aligned with forl/train.py structure.
"""

import sys
import os
import random
import time
import json
import logging
import argparse
import yaml
import wandb
import numpy as np
import torch
import gymnasium as gym

from argparse import Namespace
from typing import Optional

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.vec_env.vec_monitor import VecMonitor
from stable_baselines3.common.logger import configure

from forecasting_rl.forl.model_factory import create_model
from forecasting_rl.forl.utils import setup_logging
from forecasting_rl.common.utils import create_environment, make_env, init_tls_generator
from forecasting_rl.base.callbacks import EpisodicRewardLogger

torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = True


def train_agent(env_id: str,
                algorithm: str,
                total_timesteps: int,
                save_freq: int,
                experiment_dir: str,
                log_dir: str,
                num_envs: int,
                base_seed: int,
                logger: logging.Logger,
                net_arch: str,
                gamma: float,
                **kwargs):
    logger.info(f'Starting training on {env_id} with {num_envs} environments')

    # global seeding
    random.seed(base_seed)
    np.random.seed(base_seed)
    torch.manual_seed(base_seed)

    monitor_dir = os.path.join(experiment_dir, 'monitor')
    os.makedirs(monitor_dir, exist_ok=True)
    logger.info(f'Created monitor directory at {monitor_dir}')

    if env_id == "tls":
        tls_env_generator = init_tls_generator(base_path=os.path.join(experiment_dir, 'generated_environment'))

    # create vectorized envs with individual seeds
    env_fns = [
        make_env(i, env_id, base_seed,
                 tls_env_generator=tls_env_generator if env_id == "tls" else None)
        for i in range(num_envs)
    ]
    if len(env_fns) > 1:
        env = SubprocVecEnv(env_fns)
    else:
        env = DummyVecEnv(env_fns)
    env = VecMonitor(env)
    logger.info('Created vectorized environment')

    # instantiate the agent
    arch = [int(x) for x in net_arch.split(',')]
    policy_kwargs = dict(net_arch=dict(pi=arch, vf=arch))

    model = create_model(
        algorithm=algorithm,
        env=env,
        policy='MlpPolicy',
        policy_kwargs=policy_kwargs,
        log_dir=log_dir,
        base_seed=base_seed,
        forecast_loss_weight=0,
        forecast_horizon=0,
        gamma=gamma,
        pre_trained_agent=None,
        **kwargs
    )

    # Configure SB3's logger
    sb3_logger = configure(log_dir, ["stdout", "log", "csv", "tensorboard"])
    model.set_logger(sb3_logger)
    logger.info(f'Initialized {algorithm} agent and configured SB3 logger')

    # checkpointing
    checkpoint_path = os.path.join(experiment_dir, 'checkpoints')
    os.makedirs(checkpoint_path, exist_ok=True)
    logger.info(f'Created checkpoint directory at {checkpoint_path}')

    checkpoint_callback = CheckpointCallback(
        save_freq=save_freq,
        save_path=checkpoint_path,
        save_replay_buffer=True
    )

    eval_callback = EvalCallback(
        eval_env=env,
        n_eval_episodes=25,
        eval_freq=100_000 // num_envs,
        log_path=os.path.join(experiment_dir, 'evaluation_logs'),
        best_model_save_path=experiment_dir,
        deterministic=True,
        render=False,
        verbose=1,
    )

    logger.info(f'Starting training for {total_timesteps} timesteps')
    callbacks = [
        eval_callback,
        checkpoint_callback,
        EpisodicRewardLogger(),
    ]
    model.learn(
        total_timesteps=total_timesteps,
        callback=callbacks
    )
    logger.info('Training complete')

    # final save
    model_path = os.path.join(experiment_dir, 'final_model.zip')
    model.save(model_path)
    logger.info(f'Final model saved to {model_path}')

    return model.action_space


def test_agent(env_id: str,
               model_path: str,
               num_episodes: int,
               experiment_dir: str,
               logger: logging.Logger,
               base_seed: int):
    logger.info(f'Starting testing on {env_id} for {num_episodes} episodes')

    # open the config to get the algorithm
    with open(os.path.join(experiment_dir, 'config.json'), 'r') as f:
        config = json.load(f)
    algorithm = config['algorithm']

    from stable_baselines3 import PPO, A2C
    algo_map = {"PPO": PPO, "A2C": A2C}
    model = algo_map[algorithm].load(model_path)
    logger.info(f'Loaded model from {model_path} with algorithm {algorithm}')

    env = create_environment(env_id, record_video=False, save_dir=f'{experiment_dir}/videos')
    env.reset(seed=base_seed)
    env.action_space.seed(base_seed)
    env.observation_space.seed(base_seed)

    episode_rewards = []
    for episode in range(num_episodes):
        obs, _ = env.reset()
        done = False
        truncated = False
        episode_reward = 0
        while not (done or truncated):
            action, _ = model.predict(obs)
            obs, reward, done, truncated, info = env.step(action)
            episode_reward += reward
        episode_rewards.append(episode_reward)
        logger.info(f'Episode {episode + 1}/{num_episodes} - Reward: {episode_reward:.2f}')

    avg_reward = sum(episode_rewards) / len(episode_rewards)
    logger.info(f'Testing complete. Average reward: {avg_reward:.2f}')

    results_path = os.path.join(experiment_dir, 'test_results.txt')
    with open(results_path, 'w') as f:
        f.write(f'Average reward: {avg_reward:.2f}\n')
        f.write(f'Episode rewards: {[reward.item() if hasattr(reward, "item") else reward for reward in episode_rewards]}\n')
    logger.info(f'Test results saved to {results_path}')

    env.close()


def run(args: Namespace):
    with open('forecasting_rl/base/config.yaml', 'r') as f:
        configs = yaml.safe_load(f)[args.env_id]

    run_experiment(args, configs)


def run_experiment(args: Namespace, configs: dict):
    timestamp = time.strftime('%Y%m%d_%H%M%S')

    group_name = (
        f"{configs['algorithm']}"
        f"_gamma{configs['gamma']}"
        f"_{timestamp}"
    )

    experiment_names = []

    for seed in args.seeds:
        seed = int(seed)
        experiment_name = (
            f"{group_name}"
            f"_seed{seed}"
        )
        experiment_names.append(experiment_name)
        experiment_dir = os.path.join('forecasting_rl', 'base', 'training', args.env_id, experiment_name)
        log_dir = os.path.join(experiment_dir, 'logs')
        os.makedirs(experiment_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)

        # logging
        logger = setup_logging(experiment_dir)
        logger.info('Starting experiment with configuration:')
        logger.info(f'Environment: {args.env_id}')
        logger.info(f'Total timesteps: {configs["total timesteps"]}')
        logger.info(f'Save frequency: {args.save_freq}')
        logger.info(f'Number of environments: {configs["num_envs"]}')
        logger.info(f'Network architecture: {configs["net_arch"]}')
        logger.info(f'Gamma: {configs["gamma"]}')
        logger.info(f'Seed: {seed}')

        # save config
        config = {
            'group_name': group_name,
            'algorithm': configs['algorithm'],
            'seed': seed,
            'env_id': args.env_id,
            'total_timesteps': configs['total timesteps'],
            'save_freq': args.save_freq,
            'experiment_dir': experiment_dir,
            'net_arch': configs['net_arch'],
            'gamma': configs['gamma'],
            'timestamp': timestamp,
        }
        config_path = os.path.join(experiment_dir, 'config.json')
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        logger.info(f'Configuration saved to {config_path}')

        if args.wandb:
            wandb.init(project=f'base_{args.env_id}',
                       name=f"{experiment_name}",
                       config=config,
                       reinit=True,
                       group=f"{group_name}",
                       mode='online')

        all_configs = {f'all_configs/{k}': v for k, v in configs.items()}

        # training
        action_space = train_agent(
            env_id=args.env_id,
            algorithm=configs['algorithm'],
            total_timesteps=configs['total timesteps'],
            save_freq=args.save_freq,
            experiment_dir=experiment_dir,
            log_dir=log_dir,
            num_envs=configs['num_envs'],
            base_seed=seed,
            logger=logger,
            net_arch=configs['net_arch'],
            gamma=configs['gamma'],
            **all_configs
        )

        # testing
        test_agent(
            env_id=args.env_id,
            model_path=os.path.join(experiment_dir, 'best_model.zip'),
            num_episodes=100,
            experiment_dir=experiment_dir,
            logger=logger,
            base_seed=seed
        )

        if args.wandb:
            wandb.finish()

    return experiment_names


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--env_id', type=str, default='Hopper-v5', help='Gym environment ID')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42], help='Random seeds')
    parser.add_argument('--save_freq', type=int, default=25_000, help='Timesteps between checkpoints')
    parser.add_argument('--wandb', type=bool, default=True, help='Use WandB for logging')

    args = parser.parse_args()

    run(args)
