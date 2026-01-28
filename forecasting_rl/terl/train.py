# train.py (TERL variant following your forl structure)

import sys
import os
import time
import json
import yaml
import wandb
import torch
import random
import pickle
import logging
import argparse
import numpy as np
import gymnasium as gym

from typing import List, Callable

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.vec_env.vec_monitor import VecMonitor
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.logger import configure
from forecasting_rl.forl.utils import setup_logging
from forecasting_rl.forl.model_factory import create_model
from forecasting_rl.common.utils import init_tls_generator
from forecasting_rl.terl.wrappers import TERLPredictabilityWrapper, TerlLoggingCallback
from forecasting_rl.terl.terl_utils import get_iterator
from forecasting_rl.terl.terl_utils import _is_continuous, _make_base_env
from argparse import Namespace
from forecasting_rl.wmu.record import generate_dataset
from forecasting_rl.forl.callbacks import SapTrainingCallback

TESTING_SEED = 0


def make_terl_env_fn(env_id: str,
                     seed: int,
                     rank: int,
                     tls_env_generator,
                     wrapper_kwargs: dict) -> Callable[[], gym.Env]:
    """
    SubprocVecEnv-compatible factory: base env -> TERL wrapper.
    Use CPU inside subprocs for predictor/encoder by default
    GPU in multiprocess envs is messy has to be taken care of manually.
    """
    def thunk():
        env = _make_base_env(env_id, seed=seed + rank,
                            tls_env_generator=tls_env_generator,
                            rank=rank)
        env = TERLPredictabilityWrapper(env, **wrapper_kwargs)
        return env
    return thunk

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
                # TERL specific:
                alpha: float,
                terl_device: str,
                terl_predictor_lr: float,
                terl_batch_size: int,
                terl_update_every: int,
                terl_grad_steps: int):
    logger.info(f"Starting TERL training on {env_id} with {num_envs} envs")

    # Seeding
    random.seed(base_seed)
    np.random.seed(base_seed)
    torch.manual_seed(base_seed)

    monitor_dir = os.path.join(experiment_dir, "monitor")
    os.makedirs(monitor_dir, exist_ok=True)

    # TLS generator if needed
    tls_env_generator = None
    if env_id == "tls":
        tls_env_generator = init_tls_generator(base_path=os.path.join(experiment_dir, 'generated_environment'))

    # Wrapper kwargs
    wrapper_kwargs = dict(
        alpha=float(alpha),
        discrete_actions=not _is_continuous(env_id),
        device=terl_device,                 # "cpu" highly recommended in SubprocVecEnv
        lr=float(terl_predictor_lr),
        replay_size=int(5e4),               # local buffer (wrapper internal)
        batch_size=int(terl_batch_size),
        update_every=int(terl_update_every),
        grad_steps=int(terl_grad_steps),
    )

    # Vec env
    env_fns = [
        make_terl_env_fn(env_id, seed=base_seed, rank=i,
                         tls_env_generator=tls_env_generator,
                         wrapper_kwargs=wrapper_kwargs)
        for i in range(num_envs)
    ]
    env = SubprocVecEnv(env_fns)
    env = VecMonitor(env, filename=None)
    logger.info("Vectorized env created with TERL wrapper")

    from stable_baselines3 import PPO, SAC
    if algorithm.upper() == "SAC":
        policy = "MlpPolicy"
        arch = [int(x) for x in net_arch.split(",")]
        policy_kwargs = dict(net_arch=dict(pi=arch, qf=arch))
    else:
        policy = "MlpPolicy"
        arch = [int(x) for x in net_arch.split(",")]
        policy_kwargs = dict(net_arch=dict(pi=arch, vf=arch))

    model = create_model(
        algorithm=algorithm,
        env=env,
        policy=policy,
        policy_kwargs=policy_kwargs,
        log_dir=log_dir,
        base_seed=base_seed,
        forecast_loss_weight=0.0,
        forecast_horizon=1,
        gamma=gamma,
        pre_trained_agent=None,
    )

    # Configure SB3's logger to write to the log file
    sb3_logger = configure(log_dir, ["stdout", "log", "csv", "tensorboard"])
    model.set_logger(sb3_logger)
    logger.info(f"Initialized {algorithm} agent and configured SB3 logger")

    # Checkpointing
    checkpoint_path = os.path.join(experiment_dir, "checkpoints")
    os.makedirs(checkpoint_path, exist_ok=True)
    checkpoint_callback = CheckpointCallback(
        save_freq=save_freq,
        save_path=checkpoint_path,
        name_prefix="model",
        save_replay_buffer=False,
    )

    eval_callback = EvalCallback(
        eval_env=env,
        n_eval_episodes=25,
        eval_freq=100_000 // num_envs,
        log_path=os.path.join(experiment_dir, 'evaluation_logs'),
        best_model_save_path=os.path.join(experiment_dir),
        deterministic=True,
        render=False,
        verbose=1,
    )

    sap_training_callback = SapTrainingCallback(
        experiment_dir=experiment_dir,
        num_transitions_training=100,
        num_transitions_validation=100,
        num_transitions_testing=100,
        sap_architectures=["Transformer"],
        sap_sequence_lengths=[10],
        sap_horizons=[1, 4, 9],
        frequency=None,
    )

    callbacks = [
        eval_callback,
        checkpoint_callback,
        TerlLoggingCallback(),
        sap_training_callback,
    ]

    logger.info(f"Starting learn() for {total_timesteps} steps")
    model.learn(total_timesteps=total_timesteps, callback=callbacks)
    logger.info("Training complete")

    # Save final
    model_path = os.path.join(experiment_dir, "final.zip")
    model.save(model_path)
    logger.info(f"Final model saved to {model_path}")

    return model_path


def test_agent(env_id: str,
               model_path: str,
               num_episodes: int,
               experiment_dir: str,
               testing_seed: int,
               logger: logging.Logger,
               # TERL wrapper params for test:
               alpha: float,
               terl_device: str,
               terl_predictor_lr: float,
               terl_batch_size: int,
               terl_update_every: int,
               terl_grad_steps: int):
    from stable_baselines3 import PPO, SAC

    logger.info(f"Testing {os.path.basename(model_path)} on {env_id} for {num_episodes} episodes")

    # Load algo by extension from saved model
    algo = None
    try:
        algo = PPO.load(model_path)
    except Exception:
        algo = SAC.load(model_path)

    # Single env with wrapper (CPU for safety)
    tls_env_generator = init_tls_generator(base_path=os.path.join(experiment_dir, 'generated_environment')) if env_id == "tls" else None
    base_env = _make_base_env(env_id, seed=testing_seed, tls_env_generator=tls_env_generator, rank=0)
    env = TERLPredictabilityWrapper(
        base_env,
        alpha=float(alpha),
        discrete_actions=not _is_continuous(env_id),
        device=terl_device,
        lr=float(terl_predictor_lr),
        replay_size=int(5e4),
        batch_size=int(terl_batch_size),
        update_every=int(terl_update_every),
        grad_steps=int(terl_grad_steps),
    )

    # Rollout
    episode_rewards = []
    avg_logq_all = []
    avg_env_reward_all = []
    for ep in range(num_episodes):
        obs, _ = env.reset(seed=testing_seed + ep)
        done, truncated = False, False
        ep_reward, ep_logq_sum, ep_steps, ep_env_reward = 0.0, 0.0, 0, 0.0
        while not (done or truncated):
            action, _ = algo.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)
            ep_reward += float(reward)
            ep_steps += 1
            ep_env_reward += float(info["terl/rl_reward"])
            if "predictability/logq" in info:
                ep_logq_sum += float(info["predictability/logq"])
        episode_rewards.append(ep_reward)
        avg_env_reward_all.append(ep_env_reward)
        if ep_steps > 0:
            avg_logq_all.append(ep_logq_sum / ep_steps)
        logger.info(f"Episode {ep+1}/{num_episodes} reward={ep_reward:.2f} avg_logq={avg_logq_all[-1]:.4f} env_reward={ep_env_reward:.2f}")

    avg_reward = float(np.mean(episode_rewards))
    avg_logq = float(np.mean(avg_logq_all)) if len(avg_logq_all) > 0 else 0.0
    avg_env_reward = float(np.mean(avg_env_reward_all))
    logger.info(f"Testing complete. Avg reward={avg_reward:.2f} | Avg logq={avg_logq:.4f} | Avg env reward={avg_env_reward:.2f}")

    # Persist results
    results_txt = os.path.join(experiment_dir, "test_results_terl.txt")
    with open(results_txt, "w") as f:
        f.write(f"Average reward: {avg_reward:.2f}\n")
        f.write(f"Average predictability logq: {avg_logq:.6f}\n")
        f.write(f"Average env reward: {avg_env_reward:.2f}\n")
    results_json = os.path.join(experiment_dir, "test_results_terl.json")
    with open(results_json, "w") as f:
        json.dump({"avg_reward": avg_reward, "avg_logq": avg_logq, "avg_env_reward": avg_env_reward}, f, indent=2)

    env.close()

def run(args: Namespace):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(script_dir, 'config.yaml')
    with open(config_path, 'r') as f:
        configs = yaml.safe_load(f)[args.env_id]
    
    # get the iterator (if there is one)
    iterator_name, iterator = get_iterator(args)
    if iterator_name is None:
        run_experiment(args, configs)
    else:
        for value in iterator:
            configs[iterator_name] = value
            run_experiment(args, configs)


def run_experiment(args: Namespace, configs: dict):
    timestamp = time.strftime("%Y%m%d_%H%M%S")

    # Names & dirs
    group_name = (
        f"{configs['algorithm']}"
        f"_a{configs['alpha']}"
    )

    experiment_names: List[str] = []

    for seed in args.seeds:
        seed = int(seed)
        experiment_name = f"{group_name}_seed{seed}"
        experiment_names.append(experiment_name)

        experiment_dir = os.path.join("forecasting_rl", "terl", "training", args.env_id, experiment_name)
        log_dir = os.path.join(experiment_dir, "logs")
        os.makedirs(experiment_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)

        # Logging
        logger = setup_logging(experiment_dir)
        logger.info("Starting TERL experiment with configuration:")
        logger.info(f"Env: {args.env_id} | Algo: {configs['algorithm']}")
        logger.info(f"Timesteps: {configs['total timesteps']} | num_envs: {configs['num_envs']} | gamma: {configs['gamma']}")
        logger.info(f"TERL alpha: {configs['alpha']} | device: {args.terl_device} | pred_lr: {args.terl_predictor_lr}")
        logger.info(f"TERL batch: {args.terl_batch_size} | update_every: {args.terl_update_every} | grad_steps: {args.terl_grad_steps}")

        # Save config snapshot
        cfg_dump = {
            "group_name": group_name,
            "env_id": args.env_id,
            "algorithm": configs['algorithm'],
            "seed": seed,
            "total_timesteps": configs['total timesteps'],
            "num_envs": configs['num_envs'],
            "net_arch": configs['net_arch'],
            "gamma": configs['gamma'],
            "timestamp": timestamp,
            # TERL
            "alpha": configs['alpha'],
            "terl_device": args.terl_device,
            "terl_predictor_lr": args.terl_predictor_lr,
            "terl_batch_size": args.terl_batch_size,
            "terl_update_every": args.terl_update_every,
            "terl_grad_steps": args.terl_grad_steps,
        }
        config_path = os.path.join(experiment_dir, "config.json")
        with open(config_path, "w") as f:
            json.dump(cfg_dump, f, indent=2)
        logger.info(f"Configuration saved to {config_path}")

        # wandb (kept like your runner)
        if args.wandb:
            wandb.init(
                project=f"terl_{args.env_id}",
                name=experiment_name,
                group=group_name,
                config=cfg_dump,
                reinit=True,
                mode="online",
            )

        # Train
        model_path = train_agent(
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
            alpha=configs['alpha'],
            terl_device=args.terl_device,
            terl_predictor_lr=args.terl_predictor_lr,
            terl_batch_size=args.terl_batch_size,
            terl_update_every=args.terl_update_every,
            terl_grad_steps=args.terl_grad_steps,
        )

        # Test (single env) — use best model from eval callback
        test_agent(
            env_id=args.env_id,
            model_path=os.path.join(experiment_dir, 'best_model.zip'),
            num_episodes=100,
            experiment_dir=experiment_dir,
            testing_seed=TESTING_SEED,
            logger=logger,
            alpha=configs['alpha'],
            terl_device="cpu",  # be conservative at test-time too
            terl_predictor_lr=args.terl_predictor_lr,
            terl_batch_size=args.terl_batch_size,
            terl_update_every=args.terl_update_every,
            terl_grad_steps=args.terl_grad_steps,
        )

        if args.wandb:
            wandb.finish()
        
        # record the transition dataset
        if args.record_dataset:
            generate_dataset(
                agent_path=os.path.join(experiment_dir, 'final.zip'),
                num_transitions=[100000, 100000, 100000],
                dataset_type=["training", "validation", "testing"],
            )

    return experiment_names


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--env_id", type=str, default="Hopper-v5")
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--save_freq", type=int, default=50_000)
    p.add_argument("--wandb", type=bool, default=True)
    p.add_argument("--record_dataset", type=bool, default=True)

    
    p.add_argument("--alpha", type=float, nargs="+", default=None, help="TERL predictability weight")
    p.add_argument("--gamma", type=float, nargs="+", default=None, help="Gamma")

    # TERL-specific fixed hyperparams
    p.add_argument("--terl_device", type=str, default="cpu")
    p.add_argument("--terl_predictor_lr", type=float, default=1e-4)
    p.add_argument("--terl_batch_size", type=int, default=32)
    p.add_argument("--terl_update_every", type=int, default=1000)
    p.add_argument("--terl_grad_steps", type=int, default=8)

    args = p.parse_args()
    run(args)
