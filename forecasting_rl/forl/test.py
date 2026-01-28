"""
Standalone test runner that leverages train.py's test_agent implementation.

Usage:
    python test_runner.py --experiment_dir path/to/experiment --num_episodes 10
"""
import os
import json
import argparse
import sys
from tqdm import tqdm
import logging

# ensure project root is on path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from forecasting_rl.forl.utils import setup_logging
from forecasting_rl.forl.utils import make_prediction_env
from train import TESTING_SEED, get_log_prob
from forecasting_rl.common.utils import init_tls_generator
from forecasting_rl.common.helpers import make_serializable
from forecasting_rl.common.utils import resolve_group_name_dirs
import numpy as np
import pickle
from stable_baselines3 import PPO

def test_agent(env_id: str,
               model_path: str,
               num_episodes: int,
               experiment_dir: str,
               testing_seed: int,
               logger: logging.Logger,
               forecast_horizon: int,
               direct_penalty: bool,
               forecasting_penalty: float,
               forecasting_penalty_decay: float,
               add_predictions_to_state: bool,
               forecasting_penalty_delay: int,
               force_glosa: bool=False,
               manipulate_state_fraction: float = 0.0,
               **kwargs):
    logger.info(f'Starting testing on {env_id} for {num_episodes} episodes')

    model = PPO.load(model_path, device="cpu")
    logger.info(f'Loaded model from {model_path}')

    if env_id == "tls":
        tls_env_generator = init_tls_generator(
            base_path=os.path.join(experiment_dir, 'generated_environment'),
            manipulate_state_fraction=manipulate_state_fraction
        )
        vehicle_information = {}
    else:
        vehicle_information = None

    # seed test env independently
    test_seed = testing_seed
    env = make_prediction_env(
        env_id, forecast_horizon, direct_penalty, forecasting_penalty,
        forecasting_penalty_decay, add_predictions_to_state,
        forecasting_penalty_delay, seed=test_seed, test=True,
        tls_env_generator=tls_env_generator if env_id == "tls" else None,
        experiment_dir=experiment_dir, 
        record_video=False,
        manipulate_state_fraction=manipulate_state_fraction,
        **kwargs
    )

    forecast_blueprint = {k: None for k in range(forecast_horizon)}
    episode_information = {}
    
    for episode in range(num_episodes):
        steps = 0
        full_episode_information = {
            'obs': {},
            'actions': {},
            'log_probs': {},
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
        obs, _ = env.reset(seed=test_seed + episode)
        done = False
        truncated = False
        while not (done or truncated):
            action, _ = model.predict(obs, deterministic=True)
            log_prob, individual_probs = get_log_prob(model, obs, action)
            full_episode_information['log_probs'][steps] = log_prob
            full_episode_information['individual_probs'][steps] = individual_probs
            full_episode_information['obs'][steps] = obs
            if kwargs['all_configs/continuous_actions']:
                full_episode_information['actions'][steps] = action.reshape(forecast_horizon, -1) # (forecast_horizon, d_action)
            else:
                full_episode_information['actions'][steps] = action.reshape(1, -1) # (1, d_action)
            obs, reward, done, truncated, info = env.step(action)
            full_episode_information['forecasting_episode_reward'] += sum(info['prediction_rewards'].values())
            full_episode_information['env_episode_reward'] += info['rl_reward']
            full_episode_information['rewards'][steps] = reward
            full_episode_information['next_obs'][steps] = obs
            full_episode_information['forecasts'][steps] = forecast_blueprint.copy()
            if 'individual_rewards' in info:
                full_episode_information['emission_reward'] += info['individual_rewards']['emission_reward']
                full_episode_information['waiting_time_reward'] += info['individual_rewards']['waiting_reward']
                full_episode_information['deceleration_reward'] += info['individual_rewards']['deceleration_reward']
            if 'co2_emissions' in info:
                full_episode_information['traci_co2_emissions'] += info['co2_emissions']
            if 'waiting_time' in info:
                full_episode_information['traci_waiting_time'] += info['waiting_time']
            if 'travel_time' in info:
                full_episode_information['traci_travel_time'] += info['travel_time']
            if kwargs['all_configs/continuous_actions']:
                action = action.reshape(forecast_horizon, -1) # (forecast_horizon, d_action)
                for horizon in range(forecast_horizon):
                    if steps - horizon in full_episode_information['forecasts'].keys():
                        action_diff = np.linalg.norm(action[0] - full_episode_information['actions'][steps - horizon][horizon])
                        full_episode_information['forecasts'][steps - horizon][horizon] = action_diff
            else:
                for horizon in range(forecast_horizon):
                    if steps - horizon in full_episode_information['forecasts'].keys():
                        action_alignment = (action[0] == full_episode_information['actions'][steps - horizon][horizon]).item()
                        full_episode_information['forecasts'][steps - horizon][horizon] = action_alignment
            full_episode_information['episode_reward'] += reward
            steps += 1 
        episode_information[episode] = full_episode_information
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
        if not kwargs['all_configs/continuous_actions']: # we only need to check the complete forecasting result for discrete actions
            for step in full_episode_information['forecasts'].keys():
                if any(v is None for v in full_episode_information['forecasts'][step].values()):
                    continue
                if all(full_episode_information['forecasts'][step].values()):
                    results.append(1)
                else:
                    results.append(0)
            for step in full_episode_information['forecasts'].keys():
                if any(v is None for v in full_episode_information['forecasts'][step].values()):
                    continue
                if all(full_episode_information['forecasts'][step].values()):
                    results.append(1)
                else:
                    results.append(0)
            full_episode_information['complete_acc_results'] = sum(results) / len(results)
        else:
            sum_forecasting_differences = []
            for step in full_episode_information['forecasts'].keys():
                if any(v is None for v in full_episode_information['forecasts'][step].values()):
                    continue
                else:
                    sum_forecasting_differences.append(sum(full_episode_information['forecasts'][step].values()))
                full_episode_information['forecasts'][step] = {k: v.item() for k, v in full_episode_information['forecasts'][step].items()}
            full_episode_information['sum_forecasting_differences'] = np.array(sum_forecasting_differences).mean().item()
            differences = {}
            for h in range(forecast_horizon):
                differences[h] = np.array([full_episode_information['forecasts'][step][h] for step in full_episode_information['forecasts'].keys() if full_episode_information['forecasts'][step][h] is not None]).mean().item()
            full_episode_information['differences'] = differences
        if kwargs['all_configs/continuous_actions']:
            logger.info(
                f"Episode {episode + 1}/{num_episodes}\n"
                f"  Reward: {full_episode_information['episode_reward']:.2f}\n"
                f"  Forecasting Differences: {json.dumps(full_episode_information['differences'], indent=2)}\n"
                f"  Sum of Forecasting Differences: {full_episode_information['sum_forecasting_differences']:.3f}\n"
            )
        else:
            logger.info(
                f"Episode {episode + 1}/{num_episodes}\n"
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

    # --- averages that are common to both discrete and continuous ---
    avg_reward = sum(e['episode_reward'] for e in episode_information.values()) / len(episode_information)
    avg_forecasting_rewards = sum(e['forecasting_episode_reward'] for e in episode_information.values()) / len(episode_information)
    avg_env_rewards = sum(e['env_episode_reward'] for e in episode_information.values()) / len(episode_information)
    avg_traci_co2_emissions = sum(e['traci_co2_emissions'] for e in episode_information.values()) / len(episode_information)
    avg_traci_waiting_time = sum(e['traci_waiting_time'] for e in episode_information.values()) / len(episode_information)
    avg_emission_reward = sum(e['emission_reward'] for e in episode_information.values()) / len(episode_information)
    avg_waiting_time_reward = sum(e['waiting_time_reward'] for e in episode_information.values()) / len(episode_information)
    avg_deceleration_reward = sum(e['deceleration_reward'] for e in episode_information.values()) / len(episode_information)
    avg_traci_travel_time = sum(e['traci_travel_time'] for e in episode_information.values()) / len(episode_information)

    if kwargs['all_configs/continuous_actions']:
        # --- continuous case: distances ---
        avg_sum_forecasting_differences = (
            sum(e['sum_forecasting_differences'] for e in episode_information.values())
            / len(episode_information)
        )
        avg_differences = {}
        for h in range(forecast_horizon):
            avg_differences[h] = (
                sum(e['differences'][h] for e in episode_information.values())
                / len(episode_information)
            )

        logger.info(
            f"Testing complete. Average reward: {avg_reward:.2f}\n"
            f"  Avg per-horizon forecasting differences: {avg_differences}\n"
            f"  Avg sum of forecasting differences: {avg_sum_forecasting_differences:.3f}"
        )
    else:
        # --- discrete case: accuracies ---
        avg_forecasting_accuracies = {
            k: sum(e['acc_results'][k] for e in episode_information.values()) / len(episode_information)
            for k in range(1, forecast_horizon)
        }
        avg_complete_forecasting_result = (
            sum(e['complete_acc_results'] for e in episode_information.values())
            / len(episode_information)
        )

        logger.info(
            f"Testing complete. Average reward: {avg_reward:.2f}\n"
            f"  Avg forecasting accuracies: {avg_forecasting_accuracies}\n"
            f"  Avg complete forecasting result: {avg_complete_forecasting_result:.3f}"
        )

    # ----- write TXT results -----
    if force_glosa:
        results_name = 'test_results_glosa.txt'
    elif manipulate_state_fraction > 0:
        results_name = f'test_results_manipulate_state_{manipulate_state_fraction}.txt'
    else:
        results_name = 'test_results.txt'
    results_path = os.path.join(experiment_dir, results_name)

    with open(results_path, 'w') as f:
        f.write(f'Average reward: {avg_reward:.2f}\n')
        f.write(f'Average forecasting rewards: {avg_forecasting_rewards:.2f}\n')
        f.write(f'Average env rewards: {avg_env_rewards:.2f}\n')

        if kwargs['all_configs/continuous_actions']:
            f.write(f'Average forecasting differences per horizon: {avg_differences}\n')
            f.write(f'Average sum of forecasting differences: {avg_sum_forecasting_differences:.3f}\n')
        else:
            f.write(f'Average forecasting accuracies: {avg_forecasting_accuracies}\n')
            f.write(f'Average complete forecasting result: {avg_complete_forecasting_result:.3f}\n')

        f.write(f'Average traci co2 emissions: {avg_traci_co2_emissions:.2f}\n')
        f.write(f'Average traci waiting time: {avg_traci_waiting_time:.2f}\n')
        f.write(f'Average emission reward: {avg_emission_reward:.2f}\n')
        f.write(f'Average waiting time reward: {avg_waiting_time_reward:.2f}\n')
        f.write(f'Average deceleration reward: {avg_deceleration_reward:.2f}\n')
        f.write(f'Average traci travel time: {avg_traci_travel_time:.2f}\n')
    logger.info(f'Test results saved to {results_path}')

    # ----- write JSON results -----
    if force_glosa:
        results_name = 'test_results_glosa.json'
    elif manipulate_state_fraction > 0:
        results_name = f'test_results_manipulate_state_{manipulate_state_fraction}.json'
    else:
        results_name = 'test_results.json'
    results_json_path = os.path.join(experiment_dir, results_name)

    results_dict = {
        'avg_reward': avg_reward,
        'avg_forecasting_rewards': avg_forecasting_rewards,
        'avg_env_rewards': avg_env_rewards,
        'avg_emission_reward': avg_emission_reward,
        'avg_waiting_time_reward': avg_waiting_time_reward,
        'avg_deceleration_reward': avg_deceleration_reward,
        'avg_traci_travel_time': avg_traci_travel_time,
    }

    if kwargs['all_configs/continuous_actions']:
        results_dict['avg_differences'] = avg_differences
        results_dict['avg_sum_forecasting_differences'] = avg_sum_forecasting_differences
    else:
        results_dict['avg_forecasting_accuracies'] = avg_forecasting_accuracies
        results_dict['avg_complete_forecasting_result'] = avg_complete_forecasting_result

    if avg_traci_co2_emissions > 0:
        results_dict['avg_traci_co2_emissions'] = avg_traci_co2_emissions
    if avg_traci_waiting_time > 0:
        results_dict['avg_traci_waiting_time'] = avg_traci_waiting_time

    results_dict = make_serializable(results_dict)
    with open(results_json_path, 'w') as f:
        json.dump(results_dict, f, indent=2)

    # save the episode information as a pickle file
    if manipulate_state_fraction > 0:
        episode_information_path = os.path.join(experiment_dir, f'full_test_information_manipulate_state_{manipulate_state_fraction}.pkl')
    else:
        episode_information_path = os.path.join(experiment_dir, 'full_test_information.pkl')
    with open(episode_information_path, 'wb') as f:
        pickle.dump(episode_information, f)
    logger.info(f'Full test information saved to {episode_information_path}')

    env.close()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Test a trained PPO agent using train.py's test_agent.")
    parser.add_argument('--dataset_dir', type=str, required=False, default=None,
                        help='Path to the training experiment directory.')
    parser.add_argument('--base_path', type=str, required=False, default="forl/training/highway-fast-v0/HPC_noaddpr",
                        help='Path to the base directory.')
    parser.add_argument('--group_name', type=str, required=False, default=None,
                        help='Group name.')
    parser.add_argument('--num_episodes', type=int, default=100,
                        help='Number of episodes to test.')
    parser.add_argument('--max_processes', type=int, required=False, default=16,
                        help='Maximum number of processes to use.')
    parser.add_argument('--force_glosa', type=bool, required=False, default=False,
                        help='Force GLOSA to be active.')
    parser.add_argument('--manipulate_state_fraction', type=float, required=False, default=0,
                        help='Fraction of the state to manipulate.')
    args = parser.parse_args()

    dirs = resolve_group_name_dirs(args)
    print(f'Running test_agent for {len(dirs)} directories with {args.max_processes} processes')


    def run_test_agent(experiment_dir):
        # Load saved config
        config_path = os.path.join(experiment_dir, 'config.json')
        if not os.path.isfile(config_path):
            raise FileNotFoundError(f"Config file not found in {experiment_dir}")
        with open(config_path, 'r') as f:
            config = json.load(f)

        # Initialize logging
        logger = setup_logging(experiment_dir, test=True)
        logger.info(f"Starting test for experiment at {experiment_dir}")

        # Construct model path
        model_path = os.path.join(experiment_dir, 'best_model.zip')
        if not os.path.isfile(model_path):
            if os.path.isfile(os.path.join(experiment_dir, 'final.zip')):
                model_path = os.path.join(experiment_dir, 'final.zip')
            else:
                raise FileNotFoundError(f"Model file not found: {model_path}")

        all_configs = {f'all_configs/{k}': v for k, v in config.items()}
        all_configs['all_configs/glosa_active'] = args.force_glosa
        all_configs['all_configs/glosa_type'] = 'classic'

        # Invoke test_agent from train.py
        test_agent(
            env_id=config['env_id'],
            model_path=model_path,
            num_episodes=args.num_episodes,
            experiment_dir=experiment_dir,
            testing_seed=TESTING_SEED,
            logger=logger,
            forecast_horizon=config['forecast_horizon'],
            direct_penalty=False,
            forecasting_penalty=config['forecasting_penalty'],
            forecasting_penalty_decay=config['forecasting_penalty_decay'],
            add_predictions_to_state=config['add_predictions_to_state'],
            forecasting_penalty_delay=config['forecasting_penalty_delay'],
            force_glosa=args.force_glosa,
            manipulate_state_fraction=args.manipulate_state_fraction,
            **all_configs
        )
        #     return (experiment_dir, True, None)
        # except Exception as e:
        #     return (experiment_dir, False, str(e))
    
        # --- run sequentially or in parallel ---
    if args.max_processes == 1 or len(dirs) == 1:
        results = [run_test_agent(d) for d in dirs]
    else:
        import multiprocessing
        with multiprocessing.Pool(processes=args.max_processes) as pool:
            results = pool.map(run_test_agent, dirs)

    # --- collect failures ---
    failed_runs = [d for d, success, err in results if not success]
    for d, success, err in results:
        if not success:
            print(f"Failed to run test_agent for {d}: {err}")
        else:
            print(f"Successfully ran test_agent for {d}")

    print(f"Summary: {len(failed_runs)} failed out of {len(dirs)}")
    if failed_runs:
        print("Failed runs:", failed_runs)