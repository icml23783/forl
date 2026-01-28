import os
import tqdm
import shutil
import pickle
from multiprocessing import Pool
import sys
import configparser
import time
import libsumo as traci

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from GLOSA_gym.old_environment import BaseGlosaEnv, CentralGLOSAEnv
from agents.glosa_agent_factory import AgentFactory
from GLOSA_gym.helpers import setup_sumo_dir, add_scenario_configs

def run_recording_episode(args):
    agent, episode, config, sumo_path, experiment_name = args

    # prepare the sumo path for the current episode
    episode_sumo_path = f'{sumo_path}_{episode}'
    shutil.copytree(sumo_path, episode_sumo_path)
    time.sleep(0.1)
    # Create the environment
    if config.getboolean('Simulation', 'centralized'):
        env_class = CentralGLOSAEnv
    else:
        env_class = BaseGlosaEnv
    env = env_class(config, sumo_path, experiment_name, episode)
    print(f'Episode {episode}')
    episode_data = {'state': [], 'action': [], 'done': [], 'reward': [], 'simulation_time': [], 'start_time': []}
    state, _ = env.reset()
    time.sleep(0.1)
    start_time = env.begin_time
    done = False
    while not done:
        action, _ = agent.predict(state, deterministic=True)
        next_state, reward, done, truncation, info = env.step(action)
        episode_data['state'].append(state)
        episode_data['action'].append(action)
        episode_data['done'].append(done)
        episode_data['reward'].append(reward)
        episode_data['simulation_time'].append(env.simulation_time)
        episode_data['start_time'].append(start_time)
        state = next_state
    env.close()
    # Remove the sumo folder to free up space
    shutil.rmtree(episode_sumo_path)
    time.sleep(0.1) # necessary to avoid xml file lock
    return episode, episode_data

def record():
    # read the recording config
    config = configparser.ConfigParser()
    config.read('behavior_cloning/record.ini')

    # read the glosa config
    glosa_config = configparser.ConfigParser()
    glosa_config.read('configs/glosa_config.ini')
    glosa_config = add_scenario_configs(glosa_config)
    observation_config = configparser.ConfigParser()
    observation_config.read(f'configs/{config.get("Recording", "observation_type")}_config.ini')
    glosa_config._sections.update(observation_config._sections)

    # initialize the agent
    agent_factory = AgentFactory(agent_type=config.get('Recording', 'agent_type'))
    agent = agent_factory.create()
    
    # create the recording name
    recording_name = create_recording_name(config)

    # set up the sumo path
    sumo_path = setup_sumo_dir(glosa_config, recording_name, base_path='behavior_cloning/datasets')
    
    # Initialize the replay dictionary to store the data
    replay_dict = {}  
    
    # Prepare arguments for each episode
    total_episodes = config.getint('Recording', 'recording_episodes')
    args_list = [(agent, episode, glosa_config, sumo_path, recording_name) for episode in range(total_episodes)]
    
    # Set the number of processes to use
    num_processes = config.getint('Recording', 'num_processes')
    time.sleep(2)
    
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

def create_recording_name(config: configparser.ConfigParser):
    """
    Creates a unique recording name based on the configuration.
    
    :param config: configuration object
    :return: recording name
    """
    recording_name = f'{config.get("Recording", "agent_type")}_{time.strftime("%Y%m%d_%H%M%S")}'
    
    # Check if recording_name is a string and not 'None'
    if config.get("Recording", "recording_name") != 'None' and config.get("Recording", "recording_name") is not None:
        # Remove quotes if present
        name = config.get("Recording", "recording_name").strip("'\"")
        if name:
            recording_name = f'{name}_{recording_name}'
    
    # Create directory structure
    os.makedirs(os.path.join('behavior_cloning/datasets', recording_name), exist_ok=True)
    
    # Copy configuration files
    shutil.copy('behavior_cloning/record.ini', os.path.join('behavior_cloning/datasets', recording_name, 'record.ini'))
    shutil.copy(os.path.join('configs', 'glosa_config.ini'), os.path.join('behavior_cloning/datasets', recording_name, 'glosa_config.ini'))
    shutil.copy(os.path.join('configs', f'{config.get("Recording", "observation_type")}_config.ini'), os.path.join('behavior_cloning/datasets', recording_name, f'{config.get("Recording", "observation_type")}_config.ini'))
    return recording_name

if __name__ == '__main__':
    record()