import os
import tqdm
import shutil
import pickle
from multiprocessing import Pool
import sys
import configparser
import time
import argparse
from stable_baselines3 import PPO
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from SUMO_gym.environment import SumoPhaseTlEnv
from utilss.utils_ import read_config_file
from utilss.utils_ import setup_sumo_dir, add_scenario_configs
from utilss.tl import get_tl_infos

def run_recording_episode(args):
    agent_path, episode, source_config, target_config, sumo_path, recording_name, get_probs = args

    agent = PPO.load(agent_path)

    # prepare the sumo path for the current episode
    episode_sumo_path = f'{sumo_path}_{episode}'
    shutil.copytree(sumo_path, episode_sumo_path)
    time.sleep(0.1)

    # Create the environment
    tl_phases, tl_indexes = get_tl_infos(sumo_path, tls_id='J2')
    traffic_light = {'J2': {'phases': tl_phases, 'indexes': tl_indexes}}
    env = SumoPhaseTlEnv(config=source_config, 
                        traffic_light=traffic_light,
                        sumo_path=episode_sumo_path,
                        env_num=episode, 
                        bc_target_config=target_config)
    print(f'Episode {episode}')
    episode_data = {'state': [], 'source_state': [], 'action': [], 'done': [], 'reward': []}
    if get_probs:
        episode_data['probs'] = []
    state, _ = env.reset()
    time.sleep(0.1)
    done = False
    while not done:
        action, _ = agent.predict(state, deterministic=True)
        if get_probs:
            with torch.no_grad():
                dist = agent.policy.get_distribution(agent.policy.obs_to_tensor(state)[0])
                probs = dist.distribution.probs
                # topk_probs, topk_indexes = torch.topk(probs, k=int(agent.policy.action_space.n))
                episode_data['probs'].append(probs.cpu().numpy())
        bc_state = env.bc.state
        next_state, reward, done, truncation, info = env.step(action)
        episode_data['source_state'].append(state)
        episode_data['state'].append(bc_state)
        episode_data['action'].append(action)
        episode_data['done'].append(done)
        episode_data['reward'].append(reward)
        state = next_state
    env.close()
    # Remove the sumo folder to free up space
    shutil.rmtree(episode_sumo_path)
    time.sleep(0.1) # necessary to avoid xml file lock
    return episode, episode_data

def record(get_probs: bool = False):
    recording_config = read_config_file(os.path.join('behavior_cloning', 'record.ini'))

    # read the source config
    assert os.path.exists(recording_config.get('Recording', 'trained_source_agent_path')), f'Source agent path {recording_config.get("Recording", "trained_source_agent_path")} does not exist'
    agent_path = recording_config.get('Recording', 'trained_source_agent_path')
    source_dir = os.path.dirname(agent_path)
    source_config = read_config_file(os.path.join(os.path.dirname(source_dir), 'train_config.ini'))
    source_observation_type = source_config.get('RL-Training', 'observation_type')
    source_observation_config = read_config_file(os.path.join(os.path.dirname(source_dir), f'{source_observation_type}_configs.ini'))
    source_config._sections.update(source_observation_config._sections)
    source_config = add_scenario_configs(source_config)

    # read the target config
    target_config = read_config_file(os.path.join('configs', 'train.ini'))
    target_observation_type = recording_config.get('Recording', 'target_observation_type')
    target_observation_config = read_config_file(os.path.join('configs', f'{target_observation_type}_configs.ini'))
    target_config._sections.update(target_observation_config._sections)
    
    # create the recording name
    recording_name = create_recording_name(recording_config, source_observation_type, target_observation_type, source_dir)

    # set up the sumo path
    sumo_path = setup_sumo_dir(source_config, recording_name, base_path='behavior_cloning/datasets')
    
    # Initialize the replay dictionary to store the data
    replay_dict = {}  
    
    # Prepare arguments for each episode
    total_episodes = recording_config.getint('Recording', 'recording_episodes')
    args_list = [(agent_path, episode, source_config, target_config, sumo_path, recording_name, get_probs) for episode in range(total_episodes)]
    
    # Set the number of processes to use
    num_processes = recording_config.getint('Recording', 'num_processes')
    time.sleep(0.5)
    
    if num_processes == 1:
        results = [run_recording_episode(args) for args in tqdm.tqdm(args_list, total=total_episodes)]  
    else:
        with Pool(processes=num_processes) as pool:
            results = list(tqdm.tqdm(pool.imap_unordered(run_recording_episode, args_list), total=total_episodes))
    
    # Collect results
    for episode, episode_data in results:
        replay_dict[episode] = episode_data
    
    # Create directory if it doesn't exist
    os.makedirs(os.path.join('behavior_cloning/datasets', recording_name), exist_ok=True)
    
    # Save the recorded data to a file
    with open(os.path.join('behavior_cloning/datasets', recording_name, 'recording.pkl'), 'wb') as f:
        pickle.dump(replay_dict, f)

    print(f'Recording {recording_name} completed; Dataset saved to behavior_cloning/datasets/{recording_name}/recording.pkl')

def create_recording_name(recording_config: configparser.ConfigParser, source_observation_type: str, target_observation_type: str, source_dir: str, base_path: str = 'behavior_cloning/datasets'):
    """
    Creates a unique recording name for the behavior cloning dataset based on configuration parameters.
    
    Args:
        recording_config (configparser.ConfigParser): Configuration object containing recording settings
        source_observation_type (str): Type of observation used by the source agent
        target_observation_type (str): Type of observation to be used in the target environment
        base_path (str, optional): Base directory path for storing recordings. Defaults to 'behavior_cloning/datasets'
    
    Returns:
        str: A unique recording name combining source/target observation types, timestamp, and optional custom name
    """
    recording_name = f'{source_observation_type}_{target_observation_type}_{time.strftime("%Y%m%d_%H%M%S")}'
    
    # Check if recording_name is a string and not 'None'
    if recording_config.get("Recording", "recording_name") != 'None' and recording_config.get("Recording", "recording_name") is not None:
        # Remove quotes if present
        name = recording_config.get("Recording", "recording_name").strip("'\"")
        if name:
            recording_name = f'{name}_{recording_name}'
    
    # Create directory structure
    os.makedirs(os.path.join(base_path, recording_name), exist_ok=True)
    
    # Copy configuration files
    shutil.copy('behavior_cloning/record.ini', os.path.join(base_path, recording_name, 'record.ini'))

    # copy the source configs
    os.makedirs(os.path.join(base_path, recording_name, 'source_configs'), exist_ok=True)
    shutil.copy(os.path.join(os.path.dirname(source_dir), f'{source_observation_type}_configs.ini'), os.path.join(base_path, recording_name, 'source_configs', f'{source_observation_type}_configs.ini'))
    shutil.copy(os.path.join(os.path.dirname(source_dir), 'train_config.ini'), os.path.join(base_path, recording_name, 'source_configs', 'train.ini'))

    # copy the target configs
    os.makedirs(os.path.join(base_path, recording_name, 'target_configs'), exist_ok=True)
    shutil.copy(os.path.join('configs', f'{target_observation_type}_configs.ini'), os.path.join(base_path, recording_name, 'target_configs', f'{target_observation_type}_configs.ini'))
    shutil.copy(os.path.join('configs', 'train.ini'), os.path.join(base_path, recording_name, 'target_configs', 'train.ini'))

    return recording_name

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate behavior cloning dataset')
    parser.add_argument(
        '--get_probs',
        action='store_true',
        help='Get the top 3 probabilities for each action'
    )
    args = parser.parse_args()
    record(get_probs=args.get_probs)