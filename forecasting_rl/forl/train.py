import sys
import os
import random
import time
import json
import logging
import argparse
import pickle
import yaml
import wandb
import numpy as np
import torch
import gymnasium as gym
import libsumo as traci

from argparse import Namespace
from typing import Union, Optional, Tuple, List

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.vec_env.vec_monitor import VecMonitor
from stable_baselines3.common.logger import configure
# from stable_baselines3.common.callbacks import EvalCallback

from forecasting_rl.forl.utils import make_prediction_env, setup_logging, get_iterator, do_configs_match
from forecasting_rl.forl.callbacks import PredictionRewardCallback, ForecastingLoggingCallback, StepCallback, SapTrainingCallback, ForecastingEvalCallback
from forecasting_rl.forl.model_factory import create_model
from forecasting_rl.common.utils import init_tls_generator

from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from forecasting_rl.common.vec_normalization import CustomVecNormalize
TESTING_SEED = 0

import libsumo as traci

def train_agent(env_id: str,
                algorithm: str,
                total_timesteps: int,
                save_freq: int,
                experiment_dir: str,
                log_dir: str,
                num_envs: int,
                base_seed: int,
                logger: logging.Logger,
                forecast_horizon: int,
                direct_penalty: bool,
                buffer_penalty: bool,
                forecasting_penalty: float,
                forecasting_penalty_decay: float,
                add_predictions_to_state: bool,
                forecasting_penalty_delay: int,
                use_drc: bool,
                lstm_internal_ticks: int,
                net_arch: str,
                n_stack: int,
                forecast_loss_weight: float,
                gamma: float,
                pre_trained_agent: str,
                normalize_observation: bool,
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
        make_prediction_env(
            env_id,
            forecast_horizon,
            direct_penalty,
            forecasting_penalty,
            forecasting_penalty_decay,
            add_predictions_to_state,
            forecasting_penalty_delay,
            seed=base_seed + i,
            tls_env_generator=tls_env_generator if env_id == "tls" else None,
            rank=i,
            **kwargs
        ) for i in range(num_envs)
    ]
    if len(env_fns) > 1:
        env = SubprocVecEnv(env_fns)
    else:
        env = DummyVecEnv(env_fns)
    env = VecMonitor(env)
    if normalize_observation:
        env = CustomVecNormalize(
            env,
            training=True,
            norm_obs=normalize_observation,
            norm_reward=False,
            clip_obs=10.0,
            gamma=gamma,
            epsilon=1e-8,
            norm_obs_keys=["base_observation"]
        )

    logger.info('Created vectorized environment')

    # instantiate the agent with seed
    policy = 'MultiInputPolicy'
    arch = [int(x) for x in net_arch.split(',')]
    policy_kwargs = dict(net_arch=dict(pi=arch, vf=arch))
    
    # before we load the pre-trained agent, we need to check if the configs match
    if pre_trained_agent is not None:
        assert not do_configs_match(pre_trained_agent, kwargs), "The pre-trained agent configs do not match the current configs"

    model = create_model(
        algorithm=algorithm,
        env=env,
        policy=policy,
        policy_kwargs=policy_kwargs,
        log_dir=log_dir,    
        base_seed=base_seed,
        forecast_loss_weight=forecast_loss_weight,
        forecast_horizon=forecast_horizon,  
        gamma=gamma,
        pre_trained_agent=pre_trained_agent,
        **kwargs
    )
    
    # Configure SB3's logger to write to the log file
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
        name_prefix='ppo',
        save_replay_buffer=True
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

    eval_callback = ForecastingEvalCallback(
        eval_env=env,
        n_eval_episodes=25,
        eval_freq=100_000 // num_envs,
        log_path=os.path.join(experiment_dir, 'evaluation_logs'),
        best_model_save_path=os.path.join(experiment_dir),
        deterministic=True,
        render=False,
        verbose=1,
    )

    logger.info(f'Starting training for {total_timesteps} timesteps')
    callbacks = [
        eval_callback,
        checkpoint_callback,
        ForecastingLoggingCallback(forecast_horizon=forecast_horizon, log_dir=log_dir),
        StepCallback(),
        sap_training_callback,
    ]
    if buffer_penalty:
        callbacks.append(PredictionRewardCallback(forecasting_penalty_delay=forecasting_penalty_delay))
    model.learn(
        total_timesteps=total_timesteps,
        callback=callbacks
    )
    logger.info('Training complete')

    # save loss history locally
    if hasattr(model, 'loss_history'):
        np.savez(
            os.path.join(log_dir, 'loss_history.npz'),
            **model.loss_history
        )
        logger.info(f'Loss history saved to {log_dir}/loss_history.npz')

    # final save
    model_path = os.path.join(experiment_dir, 'final_model.zip')
    model.save(model_path)
    logger.info(f'Final model saved to {model_path}')

    return model.action_space

def get_log_prob(model: PPO, obs: Union[dict, np.ndarray], action: np.ndarray) -> Tuple[float, List[float]]:
    if isinstance(model.action_space, gym.spaces.Box):
        return 0, [0]
    if isinstance(obs, dict):
        obs_tensor = {}
        for k, v in obs.items():
            arr = np.array(v)
            if arr.ndim == 0:
                arr = arr.reshape(1)
            obs_tensor[k] = torch.as_tensor(arr, device=model.device).unsqueeze(0)
    else:
        arr = np.array(obs)
        if arr.ndim == 0:
            arr = arr.reshape(1)
        obs_tensor = torch.as_tensor(arr, device=model.device).unsqueeze(0)

    with torch.no_grad():
        dist = model.policy.get_distribution(obs_tensor)
        action_tensor = torch.as_tensor(action, device=model.device).unsqueeze(0)
        log_prob = dist.log_prob(action_tensor)

        individual_log_probs = torch.stack(
            [dist.log_prob(a) for dist, a in zip(dist.distribution, torch.unbind(action_tensor, dim=1))], dim=1
        )
        individual_probs = torch.exp(individual_log_probs).squeeze().tolist()
        return log_prob.item(), individual_probs

def run(args: Namespace):
    config_path = os.path.join(os.path.dirname(__file__), 'config.yaml')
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

    timestamp = time.strftime('%Y%m%d_%H%M%S')

    group_name = (
        f"{configs['algorithm']}"
        f"_h{configs['forecast_horizon']}"
        + (f"_pen{configs['forecasting_penalty']}" if configs['forecasting_penalty'] != 0 else "")
        + (f"_w{configs['forecasting_loss_weight']}" if configs['forecasting_loss_weight'] != 0 else "")
        + (f"_buffer" if configs['buffer_penalty'] and configs['forecasting_penalty'] > 0 else "")
        + (f"_direct" if configs['direct_penalty'] and configs['forecasting_penalty'] > 0 else "")
        + (f"_addpr" if configs['add_predictions_to_state'] else "noaddpr")
        + (f"_d{configs['forecasting_penalty_delay']}" if configs['forecasting_penalty_delay'] != 0 else "")
        + (f"_dc{configs['forecasting_penalty_decay']}" if configs['forecasting_penalty'] != 0 else "")
        + (f"_gamma{configs['gamma']}")
        + (f"_glosa{configs['glosa_active']}" if args.env_id == "tls" else "")
        + (f"_glosa_type{configs['glosa_type']}" if (args.env_id == "tls" and configs['glosa_active']) else "")
        + (f"_ptbase{args.pre_trained_agent.split('_')[-1]}" if args.pre_trained_agent is not None else "")
    )
    experiment_names = []
    
    for seed in args.seeds:
        seed = int(seed)
        # set up directories
        experiment_name = (
            f"{group_name}"
            f"_seed{seed}"
        )
        experiment_names.append(experiment_name)
        experiment_dir = os.path.join('forecasting_rl', 'forl', 'training', args.env_id, experiment_name)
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
        logger.info(f'Forecast horizon: {configs["forecast_horizon"]}')
        logger.info(f'Add predictions to state: {configs["add_predictions_to_state"]}')
        logger.info(f'Forecasting penalty: {configs["forecasting_penalty"]}')
        logger.info(f'Forecasting penalty decay: {configs["forecasting_penalty_decay"]}')
        logger.info(f'Forecasting penalty delay: {configs["forecasting_penalty_delay"]}')
        logger.info(f'Direct penalty: {configs["direct_penalty"]}')
        logger.info(f'Buffer penalty: {configs["buffer_penalty"]}')
        logger.info(f'Gamma: {configs["gamma"]}')
        logger.info(f'Seeds: {seed}')
        if args.env_id == "tls" and configs["glosa_active"]:
            logger.info(f'GLOSA active: {configs["glosa_active"]}')
            logger.info(f'GLOSA type: {configs["glosa_type"]}')
        # save config
        config = {
            'group_name': group_name,
            'env_id': args.env_id,
            'algorithm': configs["algorithm"],
            'seed': seed,
            'total_timesteps': configs["total timesteps"],
            'num_envs': configs["num_envs"],
            'forecast_horizon': configs["forecast_horizon"],
            'add_predictions_to_state': configs["add_predictions_to_state"],
            'direct_penalty': configs["direct_penalty"],
            'buffer_penalty': configs["buffer_penalty"],
            'forecasting_penalty': configs["forecasting_penalty"],
            'forecasting_penalty_decay': configs["forecasting_penalty_decay"],
            'forecasting_penalty_delay': configs["forecasting_penalty_delay"],
            'net_arch': configs["net_arch"],
            'use_drc': configs["use_drc"],
            'lstm_internal_ticks': configs["lstm_internal_ticks"] if configs["use_drc"] else None,
            'n_stack': configs["n_stack"],
            'forecasting_loss_weight': configs["forecasting_loss_weight"],
            'gamma': configs["gamma"],
            'timestamp': timestamp,
            'pre_trained_agent': args.pre_trained_agent,
            'continuous_actions': False if "continuous_actions" not in configs else configs["continuous_actions"],
            'normalize_observation': configs["normalize_observation"] if "normalize_observation" in configs else False,
        }
        if args.env_id == "tls":
            config['glosa_active'] = configs["glosa_active"]
            config['glosa_type'] = configs["glosa_type"]
        config_path = os.path.join(experiment_dir, 'config.json')
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        logger.info(f'Configuration saved to {config_path}')

        if args.wandb:
            if configs['forecasting_loss_weight'] != 0:
                project_name = f'lossforl_{args.env_id}'
            else:
                project_name = f'forl_{args.env_id}'
            wandb.init(project=project_name,
                    name=f"{experiment_name}",
                    group=f"{group_name}",
                    config=config,
                    reinit=True,
                    mode='online')
        
        all_configs = {f'all_configs/{k}': v for k, v in configs.items()}

        # training
        action_space = train_agent(
            env_id=args.env_id,
            algorithm=configs["algorithm"],
            total_timesteps=configs["total timesteps"],
            save_freq=args.save_freq,
            experiment_dir=experiment_dir,
            log_dir=log_dir,
            num_envs=configs["num_envs"],
            base_seed=seed,
            logger=logger,
            forecast_horizon=configs["forecast_horizon"],
            direct_penalty=configs["direct_penalty"],
            buffer_penalty=configs["buffer_penalty"],
            forecasting_penalty=configs["forecasting_penalty"],
            forecasting_penalty_decay=configs["forecasting_penalty_decay"],
            add_predictions_to_state=configs["add_predictions_to_state"],
            forecasting_penalty_delay=configs["forecasting_penalty_delay"],
            net_arch=configs["net_arch"],
            use_drc=configs["use_drc"],
            lstm_internal_ticks=configs["lstm_internal_ticks"] if configs["use_drc"] else None,
            n_stack=configs["n_stack"],
            forecast_loss_weight=configs["forecasting_loss_weight"],
            gamma=configs["gamma"],
            pre_trained_agent=args.pre_trained_agent,
            normalize_observation=configs["normalize_observation"] if "normalize_observation" in configs else False,
            **all_configs
        )

        # save the action space in the config
        config["continuous_actions"] = isinstance(action_space, gym.spaces.Box)
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        logger.info(f'Configuration saved to {config_path}')

        # testing
        from forecasting_rl.forl.test import test_agent
        test_agent(
            env_id=args.env_id,
            model_path=os.path.join(experiment_dir, 'best_model.zip'),
            num_episodes=100,
            experiment_dir=experiment_dir,
            testing_seed=TESTING_SEED,
            logger=logger,
            forecast_horizon=configs["forecast_horizon"],
            direct_penalty=configs["direct_penalty"],
            forecasting_penalty=configs["forecasting_penalty"],
            forecasting_penalty_decay=configs["forecasting_penalty_decay"],
            add_predictions_to_state=configs["add_predictions_to_state"],
            forecasting_penalty_delay=configs["forecasting_penalty_delay"],
            normalize_observation=configs["normalize_observation"] if "normalize_observation" in configs else False,
            **all_configs
        )

        if args.wandb:
            wandb.finish()

    return experiment_names


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--env_id', type=str, default='Hopper-v5', help='Gym environment ID')
    parser.add_argument('--seeds', type=int, nargs='+', default=[0], help='Random seeds')
    parser.add_argument('--save_freq', type=int, default=1_000, help='Timesteps between checkpoints')
    parser.add_argument('--wandb', type=bool, default=True, help='Use WandB for logging')
    parser.add_argument('--record_dataset', type=bool, default=True, help='Record the transition dataset')
    # add additional arguments which overwrite the config and allow iterating over them
    parser.add_argument('--forecast_horizon', type=int, nargs='+', help='Forecast horizon', default=None)
    parser.add_argument('--add_predictions_to_state', type=bool, nargs='+', default=None, help='Add predictions to state')
    parser.add_argument('--forecasting_penalty', type=float, nargs='+', default=None, help='Forecasting penalty')
    parser.add_argument('--forecasting_penalty_decay', type=float, nargs='+', default=None, help='Forecasting penalty decay')
    parser.add_argument('--forecasting_penalty_delay', type=int, nargs='+', default=None, help='Forecasting penalty delay')
    parser.add_argument('--forecasting_loss_weight', type=float, nargs='+', default=None, help='Forecasting loss weight')
    parser.add_argument('--gamma', type=float, nargs='+', default=None, help='Gamma')
    # add additonal arguments for the pre-trained agent
    parser.add_argument('--pre_trained_agent', type=str, default=None, help='Path to the pre-trained agent')

    args = parser.parse_args()

    run(args)