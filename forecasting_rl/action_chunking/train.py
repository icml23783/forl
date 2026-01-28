import sys
import os
import random
import json
import logging
import argparse
import numpy as np
import torch
import gymnasium as gym

from argparse import Namespace
from typing import Optional, Callable
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.vec_env.vec_monitor import VecMonitor
from stable_baselines3.common.logger import configure

from forecasting_rl.action_chunking.wrappers import ActionChunkingWrapper

from forecasting_rl.common.utils import init_tls_generator

# Testing seed (separate from training)
TESTING_SEED = 0

def setup_logging(experiment_dir: str, test: bool = False) -> logging.Logger:
    logger = logging.getLogger('action_chunking')
    logger.setLevel(logging.INFO)
    log_filename = "test.log" if test else "run.log"
    fh = logging.FileHandler(os.path.join(experiment_dir, log_filename))
    fh.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    fh.setFormatter(formatter)
    if not logger.handlers:
        logger.addHandler(fh)
    return logger

def make_action_chunking_env(
    env_id: str,
    chunk_size: int,
    seed: int,
    rank: int,
    tls_env_generator: Optional[Callable] = None,
    manipulate_state_fraction: float = 0.0,
    test: bool = False,
):
    def _init():
        single_seed = seed + rank
        random.seed(single_seed)
        np.random.seed(single_seed)
        try:
            torch.manual_seed(single_seed)
        except Exception:
            pass
        if env_id == "tls":
            base = tls_env_generator._create_env(rank)
        else:
            base = gym.make(env_id)
        try:
            base.reset(seed=single_seed)
            if hasattr(base.action_space, "seed"):
                base.action_space.seed(single_seed)
            if hasattr(base.observation_space, "seed"):
                base.observation_space.seed(single_seed)
        except Exception:
            pass

        env = ActionChunkingWrapper(base, chunk_size=chunk_size)
        env = Monitor(env)
        return env
    if test:
        if env_id == "tls":
            base = tls_env_generator._create_env(rank)
        else:
            base = gym.make(env_id)
        base.reset(seed=seed)
        base.action_space.seed(seed)
        base.observation_space.seed(seed)
        env = ActionChunkingWrapper(base, chunk_size=chunk_size)
        env = Monitor(env)
        return env
    return _init


def train_agent(
    env_id: str,
    total_timesteps: int,
    chunk_size: int,
    experiment_dir: str,
    log_dir: str,
    num_envs: int,
    base_seed: int,
    logger: logging.Logger,
    **kwargs,
) -> gym.Space:

    random.seed(base_seed)
    np.random.seed(base_seed)
    torch.manual_seed(base_seed)

    monitor_dir = os.path.join(experiment_dir, 'monitor')
    os.makedirs(monitor_dir, exist_ok=True)
    logger.info(f"Created monitor directory at {monitor_dir}")

    if env_id == "tls":
        tls_env_generator = init_tls_generator(base_path=os.path.join(experiment_dir, 'generated_environment'), manipulate_state_fraction=manipulate_state_fraction)
        vehicle_information = {}
    else:
        vehicle_information = None

    # create vectorized envs with individual seeds
    env_fns = [
        make_action_chunking_env(
            env_id=env_id,
            chunk_size=chunk_size,
            seed=base_seed,
            rank=i,
            tls_env_generator=tls_env_generator if env_id == "tls" else None,
        )
        for i in range(num_envs)
    ]
    if num_envs > 1:
        env = SubprocVecEnv(env_fns)
    else:
        env = DummyVecEnv(env_fns)

    env = VecMonitor(env)

    # instantiate PPO agent
    model = PPO(
        policy="MlpPolicy",
        env=env,
        verbose=1,
        seed=base_seed,
        tensorboard_log=log_dir,
        **kwargs
    )

    # Set SB3 logger
    sb3_logger = configure(log_dir, ["stdout", "log", "csv", "tensorboard"])
    model.set_logger(sb3_logger)

    # checkpointing
    checkpoint_path = os.path.join(experiment_dir, 'checkpoints')
    os.makedirs(checkpoint_path, exist_ok=True)
    logger.info(f"Created checkpoint directory at {checkpoint_path}")

    checkpoint_callback = CheckpointCallback(
        save_freq=max(10_000, int(total_timesteps // 10)),
        save_path=checkpoint_path,
        name_prefix="ppo",
        save_replay_buffer=True,
    )

    logger.info(f"Starting training for {total_timesteps} timesteps with {num_envs} envs")
    callbacks = [checkpoint_callback]

    model.learn(total_timesteps=total_timesteps, callback=callbacks)
    logger.info("Training complete")

    # Final save
    model_path = os.path.join(experiment_dir, f"best_model.zip")
    model.save(model_path)
    logger.info(f"Final model saved to {model_path}")

    return model.action_space

def test_agent(
    env_id: str,
    model_path: str,
    num_episodes: int,
    experiment_dir: str,
    testing_seed: int,
    logger: logging.Logger,
    chunk_size: int,
    manipulate_state_fraction: float = 0.0,
    **kwargs,
):
    """Test a trained action chunking agent."""
    logger.info(f'Starting testing on {env_id} for {num_episodes} episodes with chunk_size={chunk_size}')
    
    # Load the trained model
    model = PPO.load(model_path, device="cpu")
    logger.info(f'Loaded model from {model_path}')
    
    # Create test environment (single environment, not vectorized)
    test_seed = testing_seed
    random.seed(test_seed)
    np.random.seed(test_seed)
    torch.manual_seed(test_seed)

    if env_id == "tls":
        tls_env_generator = init_tls_generator(base_path=os.path.join(experiment_dir, 'generated_environment'), manipulate_state_fraction=manipulate_state_fraction)
        vehicle_information = {}
    else:
        vehicle_information = None
    
    env = make_action_chunking_env(
        env_id=env_id,
        chunk_size=chunk_size,
        seed=test_seed,
        rank=0,
        tls_env_generator=tls_env_generator if env_id == "tls" else None,
        test=True,
        manipulate_state_fraction=manipulate_state_fraction,
    )
    env.reset(seed=test_seed)
    if hasattr(env.action_space, "seed"):
        env.action_space.seed(test_seed)
    if hasattr(env.observation_space, "seed"):
        env.observation_space.seed(test_seed)
    
    # env = ActionChunkingWrapper(env, chunk_size=chunk_size)
    env = Monitor(env)
    
    episode_information = {}
    
    for episode in range(num_episodes):
        steps = 0
        full_episode_information = {
            'obs': {},
            'actions': {},
            'rewards': {},
            'episode_reward': 0,
            'chunk_consistency': {},  # Track if actions match the chunked action
        }
        
        obs, _ = env.reset(seed=test_seed + episode)
        done = False
        truncated = False
        
        while not (done or truncated):
            action, _ = model.predict(obs, deterministic=True)
            
            full_episode_information['obs'][steps] = obs
            full_episode_information['actions'][steps] = action
            
            obs, reward, done, truncated, info = env.step(action)
            
            full_episode_information['rewards'][steps] = reward
            full_episode_information['episode_reward'] += reward
            
            # Track chunk consistency if available in info
            if 'chunk_step' in info:
                full_episode_information['chunk_consistency'][steps] = info.get('chunk_step', None)
            
            steps += 1
        
        episode_information[episode] = full_episode_information
        
        logger.info(
            f"Episode {episode + 1}/{num_episodes}\n"
            f"  Steps: {steps}\n"
            f"  Reward: {full_episode_information['episode_reward']:.2f}"
        )
    
    # Calculate and log aggregate statistics
    avg_reward = sum(e['episode_reward'] for e in episode_information.values()) / len(episode_information)
    avg_steps = sum(len(e['rewards']) for e in episode_information.values()) / len(episode_information)
    std_reward = np.std([e['episode_reward'] for e in episode_information.values()])
    
    logger.info(
        f'\nTesting complete.\n'
        f'  Average reward: {avg_reward:.2f} ± {std_reward:.2f}\n'
        f'  Average steps: {avg_steps:.2f}'
    )

    if manipulate_state_fraction > 0:
        results_name = f'test_results_manipulate_state_{manipulate_state_fraction}'
    else:
        results_name = 'test_results'
    
    # Save test results
    results_path = os.path.join(experiment_dir, f'{results_name}.txt')
    with open(results_path, 'w') as f:
        f.write(f'Environment: {env_id}\n')
        f.write(f'Chunk size: {chunk_size}\n')
        f.write(f'Number of episodes: {num_episodes}\n')
        f.write(f'Average reward: {avg_reward:.2f}\n')
        f.write(f'Std reward: {std_reward:.2f}\n')
        f.write(f'Average steps: {avg_steps:.2f}\n')
        f.write(f'\nPer-episode results:\n')
        for episode, info in episode_information.items():
            f.write(f"  Episode {episode}: {info['episode_reward']:.2f} ({len(info['rewards'])} steps)\n")
    
    logger.info(f"Test results saved to {results_path}")
    
    # Save detailed results as JSON
    results_json_path = os.path.join(experiment_dir, f'{results_name}.json')
    results_json = {
        'env_id': env_id,
        'chunk_size': chunk_size,
        'num_episodes': num_episodes,
        'avg_reward': float(avg_reward),
        'std_reward': float(std_reward),
        'avg_steps': float(avg_steps),
        'episodes': {
            int(ep): {
                'reward': float(info['episode_reward']),
                'steps': len(info['rewards'])
            }
            for ep, info in episode_information.items()
        }
    }
    
    with open(results_json_path, 'w') as f:
        json.dump(results_json, f, indent=2)
    
    logger.info(f"Test results JSON saved to {results_json_path}")
    
    env.close()

def run(args: Namespace):
    # Create experiment/log structure
    experiment_name = f"ppo_{args.env_id}_chunk{args.chunk_size}_seed{args.seed}"
    experiment_dir = os.path.join("forecasting_rl", "action_chunking", "training", args.env_id, experiment_name)
    log_dir = os.path.join(experiment_dir, "logs")
    os.makedirs(experiment_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    logger = setup_logging(experiment_dir)
    logger.info("Starting Action Chunking experiment")
    logger.info(f"Experiment directory: {experiment_dir}")

    # Save config for reproducibility
    config = {
        "env_id": args.env_id,
        "total_timesteps": args.total_timesteps,
        "chunk_size": args.chunk_size,
        "seed": args.seed,
        "num_envs": args.num_envs,
    }
    config_path = os.path.join(experiment_dir, "config.json")   
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)
    logger.info(f"Configuration saved to {config_path}")

    # Train agent
    action_space = train_agent(
        env_id=args.env_id,
        total_timesteps=args.total_timesteps,
        chunk_size=args.chunk_size,
        experiment_dir=experiment_dir,
        log_dir=log_dir,
        num_envs=args.num_envs,
        base_seed=args.seed,
        logger=logger,
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--env_id', type=str, default='tls', help="Gymnasium environment ID")
    parser.add_argument('--total_timesteps', type=int, default=2_500_000, help="Total training timesteps")
    parser.add_argument('--chunk_size', type=int, default=10, help="Number of time steps per action chunk")
    parser.add_argument('--seed', type=int, default=42, help="Base random seed")
    parser.add_argument('--num_envs', type=int, default=8, help="Number of parallel envs")
    args = parser.parse_args()
    run(args)
