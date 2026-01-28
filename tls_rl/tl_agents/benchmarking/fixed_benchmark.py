import libsumo as traci
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(parent_dir)
from utils.config_utils import read_config_file
from typing import List
import shutil
from utils.utils_ import create_experiment_name, setup_logging, setup_sumo_dir, set_all_seeds
from SUMO_gym.environment import SumoPhaseTlEnv, PredictionSumoPhaseEnv  
from utils.environment_utils import create_environment
from utils.evaluation import Evaluator, evaluate_episode, EvaluationWriter
import numpy as np

class FixedTLSAgent:
    def __init__(self, phases: List[int], num_predictions: int = 1):
        self.phases = phases  # List of durations for each phase
        self.current_phase = 0
        self.phase_duration_counter = 0
        self.num_predictions = num_predictions  # Number of future predictions to make

    def predict(self, state, deterministic=True):
        """
        This function returns a list of actions. The first action is the actual next action to be set in the environment.
        Subsequent actions provide future predictions for the GLOSA algorithm.
        """
        predicted_actions = []

        # Update the internal state to get the next action
        if self.phase_duration_counter == self.phases[self.current_phase]:
            # Move to the next phase
            self.current_phase = (self.current_phase + 1) % len(self.phases)
            self.phase_duration_counter = 1  # Start counting from 1 for the new phase
        else:
            self.phase_duration_counter += 1

        # Append the current phase as the next action
        predicted_actions.append(self.current_phase)

        # Simulate future phases without altering the internal state
        future_phase = self.current_phase
        future_phase_duration_counter = self.phase_duration_counter

        for _ in range(self.num_predictions - 1):
            if future_phase_duration_counter == self.phases[future_phase]:
                # Advance to the next phase
                future_phase = (future_phase + 1) % len(self.phases)
                future_phase_duration_counter = 1  # Reset counter for the new phase
            else:
                future_phase_duration_counter += 1

            predicted_actions.append(future_phase)

        return [np.array(predicted_actions)], None
                

def benchmark(config_path):
        # read the config file
    config = read_config_file(config_path)

    # create the experiment name
    experiment_name = f"fixed_benchmark_glosa{config.get('GLOSA', 'penetration_rate')}_predictions{config.get('RL-Prediction', 'num_actions')}"
    
    # create the folder structure for the experiment and copy the config file
    if os.path.exists(os.path.join('benchmarks', experiment_name)):
        shutil.rmtree(os.path.join('benchmarks', experiment_name))
    os.makedirs(os.path.join('benchmarks', experiment_name))
    shutil.copy(config_path, os.path.join('benchmarks', experiment_name, 'train_config.ini'))

    # copy the sumo files to the experiment folder and setup the sumo path
    sumo_path = setup_sumo_dir(config, experiment_name, base_path='benchmarks')

    # seed the experiment
    seed = config.getint('RL-Training', 'seed')
    set_all_seeds(seed)

    # run the benchmark
    # benchmark_reward = run_benchmark(config, sumo_path, experiment_name)
    benchmark_reward = -100

    # create the environment
    env_class = PredictionSumoPhaseEnv if config.getint('RL-Prediction', 'num_actions') > 1 else SumoPhaseTlEnv

    # create the agent
    agent = FixedTLSAgent(
        phases=[3,3,3,3],  # Fixed phase durations for each phase
        num_predictions=config.getint('RL-Prediction', 'num_actions')
    )
        
    # initialize the evaluator
    evaluator = Evaluator(config.get('simulation', 'intersection'), num_actions=config.getint('RL-Prediction', 'num_actions'))

    evaluation_writer = EvaluationWriter(os.path.join('benchmarks', experiment_name), config)
    for starttime in config.get('evaluation', 'start_times').split(','):
        evaluation_summary, episode_transitions = evaluate_episode(
            agent, 
            env_class, 
            config, 
            sumo_path, 
            experiment_name, 
            int(starttime), 
            [evaluator], 
            benchmark_reward,
            path_prefix='benchmarks'
        )
        evaluation_writer.write_evaluation(evaluation_summary, 0, int(starttime))
        for p in [0,1,2]:
            if f'predictions_{p}' in evaluation_summary:
                print(f'predictions_{p} = {evaluation_summary[f"predictions_{p}"]}')
        print(f'mean waiting time = {evaluation_summary["sum_waiting_time"]/evaluation_summary["sum_vehicles"]}')
        print(f'mean co2 emissions = {evaluation_summary["sum_co2_emissions"]/evaluation_summary["sum_vehicles"]}')
    return




if __name__ == "__main__": 
    benchmark('configs/train_config.ini')