import sys
import os
import time
import json
import yaml
import wandb
import torch
import random
import logging
import argparse
import numpy as np
import gymnasium as gym

from typing import Callable, List, Optional

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # forecasting_rl
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # project root

from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.vec_env.vec_monitor import VecMonitor
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.logger import configure

from forl.utils import setup_logging, do_configs_match
from forl.model_factory import create_model
from common.utils import init_tls_generator, create_environment
from wmu.record import generate_dataset

from exforl.wrappers import ExternalForecasterWrapper
from exforl.exforl_utils import get_iterator, _is_continuous

from forl.callbacks import ForecastingLoggingCallback, SapTrainingCallback

from tls_rl.SUMO_gym.environment import VehiclesBehaveAsGlosaWrapper



TESTING_SEED = 0


def make_extpred_env_fn(env_id: str,
                        seed: int,
                        rank: int,
                        tls_env_generator,
                        wrapper_kwargs: dict,
                        kwargs: dict) -> Callable[[], gym.Env]:
    """Create a callable that builds a single ExternalForecasterWrapper environment.

    Args:
        env_id: Gymnasium environment ID or 'tls' for the SUMO TLS environment.
        seed: Base random seed.
        rank: Index offset for seeding parallel environments.
        tls_env_generator: TLS environment generator (only used when env_id == 'tls').
        wrapper_kwargs: Keyword arguments passed to ExternalForecasterWrapper.
        kwargs: Full config dict with 'all_configs/' prefixed keys.

    Returns:
        A zero-argument callable that returns a wrapped gym.Env.
    """
    def _init():
        if env_id == "tls":
            base = tls_env_generator._create_env(rank)
        else:
            base = create_environment(env_id)
            base.reset(seed=seed+rank)
            base.action_space.seed(seed+rank)
            base.observation_space.seed(seed+rank)
        env = ExternalForecasterWrapper(base, **wrapper_kwargs)
        if env_id == "tls" and kwargs['all_configs/glosa_active']:
            env = VehiclesBehaveAsGlosaWrapper(
                env,
                glosa_type=kwargs['all_configs/glosa_type'],
                forecasting_type=kwargs['all_configs/forecasting_type'],
                sap_path=kwargs['all_configs/sap_path']
            )
        return env
    return _init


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
                forecast_horizon: int,
                add_predictions_to_state: bool,
                forecasting_penalty: float,
                forecasting_penalty_decay: float,
                direct_penalty: bool,
                predictor_device: str,
                predictor_lr: float,
                train_every: int,
                num_epochs: int,
                batch_size: int,
                predictor_addpredictions_to_state: bool,
                pre_trained_agent: Optional[str],
                kwargs: dict) -> str:
    """Train an RL agent with the external forecaster wrapper.

    Returns:
        Path to the saved final model.
    """
    logger.info(f"Starting External-Forecaster training on {env_id} with {num_envs} envs")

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
        forecast_horizon=int(forecast_horizon),
        forecasting_penalty=float(forecasting_penalty),
        forecasting_penalty_decay=float(forecasting_penalty_decay),
        add_predictions_to_state=bool(add_predictions_to_state),
        direct_penalty=bool(direct_penalty),
        device=predictor_device,
        predictor_lr=float(predictor_lr),
        train_every=int(train_every),
        num_epochs=int(num_epochs),
        batch_size=int(batch_size),
        predictor_addpredictions_to_state=bool(predictor_addpredictions_to_state),
        experiment_dir=experiment_dir,
    )

    # Vec env
    env_fns = [
        make_extpred_env_fn(env_id, seed=base_seed, rank=i,
                            tls_env_generator=tls_env_generator,
                            wrapper_kwargs=wrapper_kwargs,
                            kwargs=kwargs)
        for i in range(num_envs)
    ]
    env = SubprocVecEnv(env_fns) if len(env_fns) > 1 else DummyVecEnv(env_fns)
    env = VecMonitor(env, filename=None)
    logger.info("Vectorized env created with ExternalForecasterWrapper")

    # Policy selection
    policy = "MultiInputPolicy" if isinstance(env.observation_space, gym.spaces.Dict) else "MlpPolicy"
    arch = [int(x) for x in net_arch.split(",")]
    if algorithm.upper() == "PPO":
        policy_kwargs = dict(net_arch=dict(pi=arch, vf=arch))
    else:
        policy_kwargs = dict(net_arch=dict(pi=arch, qf=arch))
    

    if pre_trained_agent is not None:
        pass
        # assert not do_configs_match(pre_trained_agent, kwargs), "The pre-trained agent configs do not match the current configs"

    model = create_model(
        algorithm=algorithm,
        env=env,
        policy=policy,
        policy_kwargs=policy_kwargs,
        log_dir=log_dir,
        base_seed=base_seed,
        forecast_loss_weight=0.0,  # external forecaster: no in-policy forecast loss
        forecast_horizon=forecast_horizon,
        gamma=gamma,
        pre_trained_agent=pre_trained_agent,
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
        ForecastingLoggingCallback(forecast_horizon=forecast_horizon),
        sap_training_callback,
    ]

    logger.info(f"Starting learn() for {total_timesteps} steps")
    model.learn(total_timesteps=total_timesteps, callback=callbacks)
    logger.info("Training complete")

    # Save final
    model_path = os.path.join(experiment_dir, "final.zip")
    model.save(model_path)
    logger.info(f"Final model saved to {model_path}")

    vec_env = env.venv
    if isinstance(vec_env, DummyVecEnv):
        predictor = vec_env.envs[0]
    elif isinstance(vec_env, SubprocVecEnv):
        predictor = vec_env.get_attr("predictor", indices=0)[0]  # predictor itself
    else:
        raise RuntimeError("Unsupported VecEnv type")

    return model_path


def test_agent(env_id: str,
               model_path: str,
               predictor_path: str,
               num_episodes: int,
               experiment_dir: str,
               testing_seed: int,
               logger: logging.Logger,
               forecast_horizon: int,
               add_predictions_to_state: bool,
               predictor_device: str,
               predictor_addpredictions_to_state: bool,
               glosa_active: bool,
               kwargs: dict,
               all_configs: dict) -> None:
    """Test a trained agent with the external forecaster wrapper.

    Runs evaluation episodes, computes per-horizon forecasting accuracy,
    and saves results to text and JSON files.
    """
    from stable_baselines3 import PPO, A2C

    logger.info(f"Testing {os.path.basename(model_path)} on {env_id} for {num_episodes} episodes")

    algo = None
    for Loader in (PPO, A2C):
        try:
            algo = Loader.load(model_path)
            break
        except Exception:
            continue
    if algo is None:
        raise RuntimeError(f"Could not load model from {model_path} via PPO/A2C loaders")

    tls_env_generator = init_tls_generator(base_path=os.path.join(experiment_dir, 'generated_environment')) if env_id == "tls" else None
    if env_id == "tls":
        base = tls_env_generator._create_env(rank=0)
    else:
        base = create_environment(env_id)
        base.reset(seed=testing_seed)
        base.action_space.seed(testing_seed)
        base.observation_space.seed(testing_seed)

    env = ExternalForecasterWrapper(
        base,
        forecast_horizon=int(forecast_horizon),
        forecasting_penalty=0,
        forecasting_penalty_decay=0,
        add_predictions_to_state=bool(add_predictions_to_state),
        direct_penalty=True,
        device=predictor_device,
        predictor_lr=0,
        train_every=0,
        num_epochs=0,
        batch_size=0,
        predictor_addpredictions_to_state=bool(predictor_addpredictions_to_state),
        experiment_dir=None,
        test=True,
    )
    predictor = torch.load(predictor_path)
    env.predictor = predictor
    if env_id == "tls" and bool(glosa_active):
        env = VehiclesBehaveAsGlosaWrapper(env, glosa_type="classic")

    forecast_blueprint = {k: None for k in range(forecast_horizon)}
    episode_information = {}

    for ep in range(num_episodes):
        full_episode_information = {
            'obs': {},
            'actions': {},
            'individual_probs': {},
            'rewards': {},
            'forecasting_episode_reward': 0,
            'env_episode_reward': 0,
            'next_obs': {},
            'forecasts': {},
            'episode_reward': 0,
            'acc_results': {},
            'complete_acc_results': 0,
            'traci_co2_emissions': 0,
            'traci_waiting_time': 0,
            'emission_reward': 0,
            'waiting_time_reward': 0,
            'deceleration_reward': 0,
            'traci_travel_time': 0,
        }
        steps = 0
        obs, _ = env.reset(seed=testing_seed + ep)
        done, truncated = False, False
        ep_reward = 0.0
        while not (done or truncated):
            action, _ = algo.predict(obs, deterministic=True)
            full_episode_information['obs'][steps] = obs
            if env_id == "tls" and bool(glosa_active):
                action = np.int64(action)
            obs, reward, done, truncated, info = env.step(action)
            full_action = np.concatenate([[action], info['predicted_actions']])
            full_episode_information['actions'][steps] = full_action
            full_episode_information['forecasting_episode_reward'] += sum(info['prediction_rewards'].values())
            full_episode_information['env_episode_reward'] += info['rl_reward']
            full_episode_information['rewards'][steps] = reward
            full_episode_information['next_obs'][steps] = obs
            full_episode_information['forecasts'][steps] = forecast_blueprint.copy()
            if "individual_rewards" in info:
                full_episode_information['emission_reward'] += info['individual_rewards']['emission_reward']
                full_episode_information['waiting_time_reward'] += info['individual_rewards']['waiting_reward']
                full_episode_information['deceleration_reward'] += info['individual_rewards']['deceleration_reward']
            if 'co2_emissions' in info:
                full_episode_information['traci_co2_emissions'] += info['co2_emissions']
            if 'waiting_time' in info:
                full_episode_information['traci_waiting_time'] += info['waiting_time']
            if 'travel_time' in info:
                full_episode_information['traci_travel_time'] += info['travel_time']
            for horizon in range(forecast_horizon):
                if steps - horizon in full_episode_information['forecasts'].keys():
                    action_alignment = (full_action[0] == full_episode_information['actions'][steps - horizon][horizon]).item()
                    full_episode_information['forecasts'][steps - horizon][horizon] = action_alignment
            full_episode_information['episode_reward'] += reward
            steps += 1 
        episode_information[ep] = full_episode_information
        for horizon in range(forecast_horizon):
            results = []
            for step in full_episode_information['forecasts'].keys():
                if full_episode_information['forecasts'][step][horizon] is not None:
                    results.append(full_episode_information['forecasts'][step][horizon])
            if len(results) == 0:
                full_episode_information['acc_results'][horizon] = np.nan
            else:
                full_episode_information['acc_results'][horizon] = sum(results) / len(results)
        results = []
        for step in full_episode_information['forecasts'].keys():
            if any(v is None for v in full_episode_information['forecasts'][step].values()):
                continue
            if all(full_episode_information['forecasts'][step].values()):
                results.append(1)
            else:
                results.append(0)
        full_episode_information['complete_acc_results'] = sum(results) / len(results)
        logger.info(
            f"Episode {ep + 1}/{num_episodes}\n"
            f"  Reward: {full_episode_information['episode_reward']:.2f}\n"
            f"  Forecasting Accuracies: {json.dumps(full_episode_information['acc_results'], indent=2)}\n"
            f"  Complete Forecasting Result: {full_episode_information['complete_acc_results']:.3f}\n"
            f"  Traci CO2 Emissions: {full_episode_information['traci_co2_emissions']:.2f}\n"
            f"  Traci Waiting Time: {full_episode_information['traci_waiting_time']:.2f}\n"
            f"  Emission Reward: {full_episode_information['emission_reward']:.2f}\n"
            f"  Waiting Time Reward: {full_episode_information['waiting_time_reward']:.2f}\n"
            f"  Deceleration Reward: {full_episode_information['deceleration_reward']:.2f}\n"
            f"  Traci Travel Time: {full_episode_information['traci_travel_time']:.2f}"
        )

    avg_reward = sum(e['episode_reward'] for e in episode_information.values()) / len(episode_information)
    avg_forecasting_rewards = sum(e['forecasting_episode_reward'] for e in episode_information.values()) / len(episode_information)
    avg_env_rewards = sum(e['env_episode_reward'] for e in episode_information.values()) / len(episode_information)
    avg_forecasting_accuracies = {k: sum(e['acc_results'][k] for e in episode_information.values()) / len(episode_information) for k in range(1, forecast_horizon)}
    avg_complete_forecasting_result = sum(e['complete_acc_results'] for e in episode_information.values()) / len(episode_information)
    avg_traci_co2_emissions = sum(e['traci_co2_emissions'] for e in episode_information.values()) / len(episode_information)
    avg_traci_waiting_time = sum(e['traci_waiting_time'] for e in episode_information.values()) / len(episode_information)
    avg_emission_reward = sum(e['emission_reward'] for e in episode_information.values()) / len(episode_information)
    avg_waiting_time_reward = sum(e['waiting_time_reward'] for e in episode_information.values()) / len(episode_information)
    avg_deceleration_reward = sum(e['deceleration_reward'] for e in episode_information.values()) / len(episode_information)
    avg_traci_travel_time = sum(e['traci_travel_time'] for e in episode_information.values()) / len(episode_information)
    logger.info(f'Testing complete. Average reward: {avg_reward:.2f} - Average forecasting accuracies: {avg_forecasting_accuracies} - Average complete forecasting result: {avg_complete_forecasting_result}')


    results_name = 'test_results.txt'
    results_path = os.path.join(experiment_dir, results_name)
    with open(results_path, 'w') as f:
        f.write(f'Average reward: {avg_reward:.2f}\n')
        f.write(f'Average forecasting rewards: {avg_forecasting_rewards:.2f}\n')
        f.write(f'Average env rewards: {avg_env_rewards:.2f}\n')
        f.write(f'Average forecasting accuracies: {avg_forecasting_accuracies}\n')
        f.write(f'Average complete forecasting result: {avg_complete_forecasting_result}\n')
        f.write(f'Average traci co2 emissions: {avg_traci_co2_emissions:.2f}\n')
        f.write(f'Average traci waiting time: {avg_traci_waiting_time:.2f}\n')
        f.write(f'Average emission reward: {avg_emission_reward:.2f}\n')
        f.write(f'Average waiting time reward: {avg_waiting_time_reward:.2f}\n')
        f.write(f'Average deceleration reward: {avg_deceleration_reward:.2f}\n')
        f.write(f'Average traci travel time: {avg_traci_travel_time:.2f}')
    logger.info(f'Test results saved to {results_path}')

    results_name = 'test_results.json'
    results_json_path = os.path.join(experiment_dir, results_name)
    results_dict = {
        'avg_reward': avg_reward,
        'avg_forecasting_rewards': avg_forecasting_rewards,
        'avg_env_rewards': avg_env_rewards,
        'avg_forecasting_accuracies': avg_forecasting_accuracies,
        'avg_complete_forecasting_result': avg_complete_forecasting_result,
        'avg_emission_reward': avg_emission_reward,
        'avg_waiting_time_reward': avg_waiting_time_reward,
        'avg_deceleration_reward': avg_deceleration_reward,
        'avg_traci_travel_time': avg_traci_travel_time,
    }
    if avg_traci_co2_emissions > 0:
        results_dict['avg_traci_co2_emissions'] = avg_traci_co2_emissions
    if avg_traci_waiting_time > 0:
        results_dict['avg_traci_waiting_time'] = avg_traci_waiting_time
    with open(results_json_path, 'w') as f:
        json.dump(results_dict, f, indent=2)


    env.close()


def run(args: argparse.Namespace) -> None:
    """Entry point: load config, optionally sweep one parameter, and run experiments."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(script_dir, 'config.yaml')
    with open(config_path, 'r') as f:
        configs = yaml.safe_load(f)[args.env_id]

    iterator_name, iterator = get_iterator(args)
    if iterator_name is None:
        run_experiment(args, configs)
    else:
        for value in iterator:
            configs[iterator_name] = value
            run_experiment(args, configs)


def run_experiment(args: argparse.Namespace, configs: dict) -> List[str]:
    """Run training and testing for all seeds with the given configuration."""
    timestamp = time.strftime("%Y%m%d_%H%M%S")

    group_name = (
        f"{configs['algorithm']}"
        f"_h{configs['forecast_horizon']}"
        + (f"_pen{configs['forecasting_penalty']}" if configs['forecasting_penalty'] != 0 else "")
        + (f"_dc{configs['forecasting_penalty_decay']}" if configs['forecasting_penalty'] != 0 else "")
        + (f"_{'addpr' if configs['add_predictions_to_state'] else 'noaddpr'}")
        + (f"_pad{args.predictor_addpredictions_to_state}")
        + f"_pft{args.train_every}"
        + (f"_{'direct' if configs['direct_penalty'] else 'buffer'}")
        + (f"_gamma{configs['gamma']}")
        + (f"_glosa{configs['glosa_active']}" if args.env_id == "tls" else "")
        + (f"_glosa_type{configs['glosa_type']}" if (args.env_id == "tls" and configs['glosa_active']) else "")
        + (f"_ptbase{args.pre_trained_agent.split('_')[-1]}" if args.pre_trained_agent is not None else "")
    )

    experiment_names: List[str] = []

    for seed in args.seeds:
        seed = int(seed)
        experiment_name = f"{group_name}_seed{seed}"
        experiment_names.append(experiment_name)

        experiment_dir = os.path.join("exforl", "training", args.env_id, experiment_name)
        log_dir = os.path.join(experiment_dir, "logs")
        os.makedirs(experiment_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)

        # Logging
        logger = setup_logging(experiment_dir)
        logger.info("Starting External-Forecaster experiment with configuration:")
        logger.info(f"Env: {args.env_id} | Algo: {configs['algorithm']}")
        logger.info(f"Timesteps: {configs['total timesteps']} | num_envs: {configs['num_envs']} | gamma: {configs['gamma']}")
        logger.info(f"Forecast horizon: {configs['forecast_horizon']} | add_pr: {configs['add_predictions_to_state']} | direct_pen: {configs['direct_penalty']}")
        logger.info(f"Penalty: {configs['forecasting_penalty']} | decay: {configs['forecasting_penalty_decay']}")
        logger.info(f"Predictor device: {args.predictor_device} | lr: {args.predictor_lr} | train_every: {args.train_every} | num_epochs: {args.num_epochs} | batch_size: {args.batch_size}")

        # Save config snapshot
        cfg_dump = {
            "group_name": group_name,
            "env_id": args.env_id,
            "algorithm": configs['algorithm'],
            "seed": seed,
            "total_timesteps": configs['total timesteps'],
            "num_envs": configs['num_envs'],
            "forecast_horizon": configs['forecast_horizon'],
            "add_predictions_to_state": configs['add_predictions_to_state'],
            "direct_penalty": configs['direct_penalty'],
            "forecasting_penalty": configs['forecasting_penalty'],
            "forecasting_penalty_decay": configs['forecasting_penalty_decay'],
            "net_arch": configs['net_arch'],
            "gamma": configs['gamma'],
            "timestamp": timestamp,
            # predictor runtime settings
            "predictor_device": args.predictor_device,
            "predictor_lr": args.predictor_lr,
            "train_every": args.train_every,
            "num_epochs": args.num_epochs,
            "batch_size": args.batch_size,
            "predictor_addpredictions_to_state": args.predictor_addpredictions_to_state,
        }
        config_path = os.path.join(experiment_dir, "config.json")
        with open(config_path, "w") as f:
            json.dump(cfg_dump, f, indent=2)
        logger.info(f"Configuration saved to {config_path}")

        if args.wandb:
            wandb.init(
                project=f"exforl_{args.env_id}",
                name=experiment_name,
                group=group_name,
                config=cfg_dump,
                reinit=True,
                mode="online",
            )

        all_configs = {f'all_configs/{k}': v for k, v in configs.items()}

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
            forecast_horizon=configs['forecast_horizon'],
            add_predictions_to_state=configs['add_predictions_to_state'],
            forecasting_penalty=configs['forecasting_penalty'],
            forecasting_penalty_decay=configs['forecasting_penalty_decay'],
            direct_penalty=configs['direct_penalty'],
            predictor_device=args.predictor_device,
            predictor_lr=args.predictor_lr,
            train_every=args.train_every,
            num_epochs=args.num_epochs,
            batch_size=args.batch_size,
            predictor_addpredictions_to_state=args.predictor_addpredictions_to_state,
            pre_trained_agent=args.pre_trained_agent,
            kwargs=all_configs,
        )

        # Test (single env) — use best model from eval callback
        test_agent(
            env_id=args.env_id,
            model_path=os.path.join(experiment_dir, 'best_model.zip'),
            predictor_path=os.path.join(experiment_dir, "predictor.pkl"),
            num_episodes=100,
            experiment_dir=experiment_dir,
            testing_seed=TESTING_SEED,
            logger=logger,
            forecast_horizon=configs['forecast_horizon'],
            add_predictions_to_state=configs['add_predictions_to_state'],
            predictor_device="cpu",
            predictor_addpredictions_to_state=args.predictor_addpredictions_to_state,
            glosa_active=args.glosa_active,
            kwargs=all_configs,
            all_configs=all_configs,
        )

        if args.wandb:
            wandb.finish()

        if args.record_dataset:
            generate_dataset(
                agent_path=os.path.join(experiment_dir, 'final.zip'),
                num_transitions=[100000, 50000, 50000],
                dataset_type=["training", "validation", "testing"],
            )

    return experiment_names


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--env_id", type=str, default="Hopper-v5", help="Gym environment ID")
    p.add_argument("--seeds", type=int, nargs="+", default=[9999], help="Random seeds")
    p.add_argument("--save_freq", type=int, default=50_000, help="Timesteps between checkpoints")
    p.add_argument("--wandb", type=bool, default=True, help="Use WandB for logging")
    p.add_argument("--record_dataset", type=bool, default=True, help="Record the transition dataset")

    # sweeps: allow at most one at a time
    p.add_argument("--forecast_horizon", type=int, nargs="+", default=None)
    p.add_argument("--add_predictions_to_state", type=bool, nargs="+", default=None)
    p.add_argument("--forecasting_penalty", type=float, nargs="+", default=None)
    p.add_argument("--forecasting_penalty_decay", type=float, nargs="+", default=None)
    p.add_argument("--gamma", type=float, nargs="+", default=None)

    # predictor/runtime
    p.add_argument("--predictor_addpredictions_to_state", type=bool, default=False)
    p.add_argument("--predictor_device", type=str, default="cpu")
    p.add_argument("--predictor_lr", type=float, default=3e-4)
    p.add_argument("--train_every", type=int, default=10000)
    p.add_argument("--num_epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=64)

    # glosa
    p.add_argument("--glosa_active", type=bool, default=False)

    # pre-trained agent
    p.add_argument('--pre_trained_agent', type=str, default=None, help='Path to the pre-trained agent')

    # pre-trained predictor
    p.add_argument('--pre_trained_predictor', type=str, default=None, help='Path to the pre-trained predictor')


    args = p.parse_args()
    run(args)