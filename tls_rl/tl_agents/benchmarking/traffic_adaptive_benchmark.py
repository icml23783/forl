import sys
sys.path.append('../')

import libsumo as traci
import os
import shutil
from utils.evaluation import Evaluator, EvaluationWriter
from utils.config_utils import read_config_file
from utils.environment_utils import create_recording_env
import tqdm
from SUMO_gym.environment import SumoTlEnv

class TrafficAdaptiveBenchamrkEnv(SumoTlEnv): 
    def __init__(self, config, base_path, sumo_path, experiment_name, benchmark_reward):
        super().__init__(config, base_path, sumo_path, experiment_name, benchmark_reward)

    def step(self, action):
        state, reward, done, info = super().step(action)
        return state, reward, done, info

def main(config_path):
    config = read_config_file(config_path)

    env = create_recording_env(
        config=config,
        base_path='trainings',
        sumo_path=sumo_path,
        experiment_name=experiment_name,
        env_class=env_class,
    )

    state = env.reset(**{'start_time': start_time})
    done = False
    total_reward = 0

    episode_data = {'state': [], 'action': [], 'done': [], 'reward': []}

    preds = {}
    alignment = []

    # Initialize the progress bar
    progress_bar = tqdm(total=3600/5, desc="Evaluating Episode") # approximation of the number of steps needed to evaluate an episode
    step_count = 0
    while not done:
        action, _ = agent.predict(state, deterministic=True)
        if comparative_agent is not None:
            comparative_action, _ = comparative_agent.predict(state, deterministic=True)
            alignment.append(action[0][0].item() == comparative_action.item())
        next_state, reward, done, info = env.step(action)
        total_reward += reward
        state = next_state
        step_count += 1

        # update the alignment and predictions
        info = info[0]
        if 'prediction_alignment' in info.keys():
            alignment.append(info['prediction_alignment'])
        if 'predictions' in info.keys():
            for key, value in info['predictions'].items():
                if key not in preds:
                    preds[key] = []
                preds[key].append(value)
        
        # Update the progress bar
        progress_bar.update(1)

    # Close the progress bar
    progress_bar.close()
    
    env.close()

if __name__ == "__main__":
    main('/configs/traffic_adaptive_benchmark.ini')