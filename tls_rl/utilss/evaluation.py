import ast
import configparser
import json
import os
import pickle
import shutil
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import libsumo as traci
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from openpyxl import Workbook
from tqdm import tqdm
from stable_baselines3 import PPO
from utilss.environment import create_recording_env
from gymnasium.spaces import MultiDiscrete
from utilss.utils_ import add_prediction_configs
class Evaluator:
    def __init__(self, tl_id: str, post_tl_duration: int = 10, num_actions: int = 1, create_video: bool = False):
        """
        Initializes the evaluation utility for a traffic light.

        Args:
            tl_id (str): The identifier for the traffic light.
            post_tl_duration (int, optional): The duration after the traffic light changes state. Defaults to 10.
            num_actions (int, optional): The number of actions the traffic light agent predicts. Defaults to 1 for normal rl-training.
        """
        self.vehicles = {} # keeps thack of all vehicles that approach the traffic light during the simulation
        self.timestep_vehicles = {} # keeps track of the vehicles of the current timestep and saves information for plotting
        self.timestep_tl_index = {}
        self.traffic_light = tl_id
        self.post_tl_duration = post_tl_duration
        self.num_actions = 1
        self.create_video = create_video

        self.intersection_center = None
        self.intersection_radius = 100

        if num_actions > 1:
            self.num_actions = num_actions
            self.predictions = {k: [] for k in range(1, num_actions)} # create a dictionaly to store the false and corret predictions for each action

        self.rewards = {'rl': [], 'prediction': []}

    def update(self):
        if self.intersection_center is None:
            self.intersection_center = traci.junction.getPosition(self.traffic_light)

        timestep= traci.simulation.getTime()
        self.timestep_vehicles[timestep] = {}
        self.timestep_tl_index[timestep] = traci.trafficlight.getPhase(self.traffic_light)
        all_vehicles = traci.vehicle.getIDList()
        current_tl_vehicles = []
        # get the vehicles that are approaching the traffic light
        for vehicle in all_vehicles:
            next_tls = traci.vehicle.getNextTLS(vehicle)
            if len(next_tls) > 0:
                next_tl = next_tls[0][0]  # Get the ID of the next traffic light
                if next_tl == self.traffic_light:
                    current_tl_vehicles.append(vehicle)
                    if vehicle not in self.vehicles:
                        self.vehicles[vehicle] = {'waiting_time': 0,
                                                  'travel_time': 0,
                                                  'co2_emissions': 0,
                                                  'accelerations': [],
                                                  'post_tl_duration': 0}
            
            self.timestep_vehicles[timestep][vehicle] = {'position': traci.vehicle.getPosition(vehicle)}
        
        # update the evaluation metrics for each vehicle
        for vehicle in self.vehicles:
            if vehicle not in current_tl_vehicles:
                self.vehicles[vehicle]['post_tl_duration'] += 1
            if self.vehicles[vehicle]['post_tl_duration'] < self.post_tl_duration: # only get the metrics for the vehicles that are still approaching the traffic light or have just passed it
                self.vehicles[vehicle]['travel_time'] += 1
                co2_emissions = traci.vehicle.getCO2Emission(vehicle)
                if co2_emissions < 0:
                    co2_emissions = 0
                self.vehicles[vehicle]['co2_emissions'] += co2_emissions / 1e6 # saving the co2 emissions in kg not mg
                self.vehicles[vehicle]['accelerations'].append(traci.vehicle.getAcceleration(vehicle))
                if traci.vehicle.getSpeed(vehicle) < 0.1:
                    self.vehicles[vehicle]['waiting_time'] += 1
    
    def update_rewards(self, rl_reward: float, prediction_rewards: float):
        self.rewards['rl'].append(rl_reward)
        self.rewards['prediction'].append(sum(prediction_rewards.values()))
    
    def create_visualization(self, name: str = None) -> str:
        """
        Creates a video of the self.timestep_vehicles dictionary.
        Plots the vehicles in the network as dots on a 2D plane to show the traffic flow.
        """
        # Extract the timesteps and sort them
        timesteps = sorted(self.timestep_vehicles.keys())

        # Determine plot limits with some padding
        x_min, x_max = self.intersection_center[0] - self.intersection_radius, self.intersection_center[0] + self.intersection_radius
        y_min, y_max = self.intersection_center[1] - self.intersection_radius, self.intersection_center[1] + self.intersection_radius

        # Create a figure and axis
        fig, ax = plt.subplots(figsize=(8, 6), dpi=100)
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_xlabel('X position')
        ax.set_ylabel('Y position')

        # Create a scatter plot
        scatter = ax.scatter([], [], s=10, c='blue')

        # Function to update the scatter plot for each frame
        with tqdm(total=len(timesteps), desc="Creating Animation") as pbar:
            def update(frame: int) -> Tuple[plt.Artist]:
                timestep = timesteps[frame]
                vehicles = self.timestep_vehicles[timestep]
                if len(vehicles) > 0:
                    positions = np.array([data['position'] for data in vehicles.values()])
                    tl_phase = self.timestep_tl_index[timestep]
                    scatter.set_offsets(positions)
                    ax.set_title(f'Traffic Flow Visualization - Timestep {timestep} - TL Phase {tl_phase}')
                    pbar.update(1)
                return scatter,
            # Create the animation
            anim = FuncAnimation(fig, update, frames=len(timesteps), interval=50, blit=True)

            # Save the animation as a video
            if name is not None:
                video_name = f'traffic_flow_visualization_{name}.gif'
            else:
                unique_hash = uuid.uuid4().hex
                video_name = f'traffic_flow_visualization_{unique_hash}.gif'
            anim.save(video_name, writer='PillowWriter', fps=30)

        plt.close(fig)  # Close the figure to prevent display in interactive environments

        return video_name

    def create_summary(self) -> Dict[str, Any]:
        # create the visualization
        if self.create_video:
            video_name = self.create_visualization()
        else:
            video_name = None

        sum_waiting_time = sum([self.vehicles[vehicle]['waiting_time'] for vehicle in self.vehicles])
        sum_travel_time = sum([self.vehicles[vehicle]['travel_time'] for vehicle in self.vehicles])
        sum_co2_emissions = sum([self.vehicles[vehicle]['co2_emissions'] for vehicle in self.vehicles])
        sum_vehicles = len(self.vehicles)
        mean_waiting_time = sum_waiting_time / sum_vehicles
        mean_travel_time = sum_travel_time / sum_vehicles
        mean_co2_emissions = sum_co2_emissions / sum_vehicles
        accelerations = [self.vehicles[vehicle]['accelerations'] for vehicle in self.vehicles]
        waiting_times = [self.vehicles[vehicle]['waiting_time'] for vehicle in self.vehicles]
        travel_times = [self.vehicles[vehicle]['travel_time'] for vehicle in self.vehicles]
        co2_emissions = [self.vehicles[vehicle]['co2_emissions'] for vehicle in self.vehicles]
        num_switches, phase_allocation = self._get_phase_statistics()

        results = {
            'sum_waiting_time': sum_waiting_time,
            'sum_waiting_time': sum_waiting_time,
            'sum_travel_time': sum_travel_time,
            'sum_co2_emissions': sum_co2_emissions,
            'sum_vehicles': sum_vehicles,
            'waiting_times': waiting_times,
            'travel_times': travel_times,
            'co2_emissions': co2_emissions,
            'accelerations': accelerations,
            'mean_waiting_time': mean_waiting_time,
            'mean_travel_time': mean_travel_time,
            'mean_co2_emissions': mean_co2_emissions,
            'num_switches': num_switches,
            'phase_allocation': phase_allocation
        }

        # Add the accuracy of the predictions to the results
        if self.num_actions > 1:
            accuracy = {k: sum(v) / len(v) if len(v) > 0 else None for k, v in self.predictions.items()}
            for key, value in accuracy.items():
                results[f'mean_accuracy_action_{key}'] = value
        
        # Add the rewards to the results
        results['rl-reward'] = sum(self.rewards['rl'])
        results['prediction-reward'] = sum(self.rewards['prediction'])

        # Reset the evaluation trackers for the next evaluation
        self._reset()
        return results, video_name
    
    def _get_phase_statistics(self) -> Tuple[int, float, Dict[int, int]]:
        """
        Get the number of phase switches, the mean duration of each phase and the allocation of each phase.
        """
        phase_duration = {}
        phase_allocation = {}
        num_switches = 0
        last_phase = None
        for timestep, phase in self.timestep_tl_index.items():
            if last_phase is not None and phase != last_phase:
                num_switches += 1
            last_phase = phase
            if phase not in phase_duration:
                phase_duration[phase] = 0
            phase_duration[phase] += 1

        return num_switches, phase_duration

    def _reset(self):
        self.timestep_vehicles = {}
        self.vehicles = {}
        if self.num_actions > 1:
            self.predictions = {k: [] for k in range(1, self.num_actions)}
        self.rewards = {'rl': [], 'prediction': []}


def evaluate_episode(
    agent: Union[str, Any], 
    env_class: Any, 
    config: configparser.ConfigParser, 
    traffic_light: Dict[str, Dict[str, int]],
    sumo_path: str, 
    experiment_name: str,
    random_traffic: bool, 
    iter: int,
    v2x_penetration: float,
    evaluator: Optional[Evaluator], 
    benchmark_reward: Optional[float]=None,
    comparative_agent: Optional[Any] = None,
    predictive_agent: bool = False,
    path_prefix: str = 'runs'
) -> Dict[str, Any]:
    """
    Evaluates a single episode of the agent in the given environment.

    Args:
        agent (Any): The agent to be evaluated.
        env_class (Any): The environment class to be used.
        config (configparser.ConfigParser): Configuration object.
        sumo_path (str): Path to the SUMO binary.
        experiment_name (str): Name of the experiment.
        iter (int): Iteration for the evaluation. Can be either the start time or the traffic demand depending on the random traffic case.
        v2x_penetration (float): V2X penetration rate for the evaluation.
        evaluator (Optional[Evaluator]): Evaluator instance.
        benchmark_reward (Optional[float]): Benchmark reward for the evaluation.
        comparative_agent (Optional[Any]): Comparative agent for the evaluation.
        path_prefix (str): Prefix for the path to the evaluation results.

    Returns:
        Dict[str, Any]: Summary of the evaluation including total reward and other metrics.
    """
    if random_traffic:
        traffic_demand = iter
    else:
        start_time = iter
    if isinstance(agent, str):
        agent = PPO.load(agent)
        if isinstance(agent.action_space, MultiDiscrete):
            predictive_agent = True
            config = add_prediction_configs(config)
    
    
    # Create the environment
    env = create_recording_env(
        process_num=1000,
        config=config,
        traffic_light=traffic_light,
        sumo_path=sumo_path,
        experiment_name=experiment_name,
        env_class=env_class,
        evaluator=evaluator,
        benchmark_reward=benchmark_reward,
        path_prefix=path_prefix,
        create_predictions=predictive_agent
    )
    if random_traffic:
        state = env.reset(**{'traffic_demand': traffic_demand, 'v2x_penetration': v2x_penetration})
    else:
        state = env.reset(**{'start_time': start_time, 'v2x_penetration': v2x_penetration})
    done = False
    total_reward = 0
    if predictive_agent:
        prediction_reward = 0
        rl_reward = 0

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
        if predictive_agent:
            prediction_reward += float(np.sum(list(info[0]['prediction_rewards'].values())))
            rl_reward += float(info[0]['rl_reward'])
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

    print(f'Total Reward: {total_reward}')

    evaluation_summary, video_name = evaluator.create_summary()
    evaluation_summary['total_reward'] = total_reward.item()
    if predictive_agent:
        evaluation_summary['prediction_reward'] = prediction_reward
        evaluation_summary['rl_reward'] = rl_reward
        for key, value in preds.items():
            evaluation_summary[f'mean_accuracy_prediction_{key+1}'] = sum(value) / len(value)
    if len(alignment) > 0:
        print(f'Mean Alignment: {sum(alignment) / len(alignment)}')
    for key, value in preds.items():
        if len(value) > 0:
            print(f'Mean Prediction for {key}: {sum(value) / len(value)}')

    return evaluation_summary, episode_data, video_name



class EvaluationWriter:
    """
    Class to write the evaluation results to an excel file. Each result of a scenario is written to a new sheet.
    Within the sheet new evaluations are written as a new row.
    :param path: (str) parent path to the excel file
    :param config: (configparser.ConfigParser) configuration object
    """
    def __init__(self, path: str, config: configparser.ConfigParser):
        self.path = path
        self.video_path = os.path.join(path, 'visualizations')
        os.makedirs(self.video_path, exist_ok=True)
        self.wb = Workbook()
        self.scenarios = self._get_scenarios(config) # scenarios are defined as {start_time}_{v2x_penetration} or {traffic_demand}_{v2x_penetration}
        self.sheets = {}
        self.metrics = None
        self.additional_metrics = ['num_switches', 'phase_allocation']
        for scenario in self.scenarios:
            # Creating a new sheet for each 
            self.sheets[scenario] = self.wb.create_sheet(title=f'Scenario_{scenario}')
    
    def _get_scenarios(self, config: configparser.ConfigParser) -> List[int]:
        if config.getboolean('simulation', 'random_traffic'):
            bases = ast.literal_eval(config.get('evaluation', 'traffic_demands'))
        else:
            bases = ast.literal_eval(config.get('evaluation', 'start_times'))
        v2x_penetration_rates = ast.literal_eval(config.get('evaluation', 'v2x_penetration'))
        scenarios = []
        for base in bases:
            for penetration_rate in v2x_penetration_rates:
                scenarios.append(f'{base}_{penetration_rate}')
        return scenarios
    
    def write_evaluation(self, results: Dict[str, Dict[str, float]], evaluation_name: str, scenario: str, video_name: str = None):
        """
        Write the evaluation results to the excel file
        :param results: (Dict) evaluation results of each scenario
        :param evaluation_name: (str) name of the evalduation
        """
        self._init_metrics(results)
        mean_results = {key: value for key, value in results.items() if key.startswith('mean')}
        mean_results.update({key: value for key, value in results.items() if key in self.additional_metrics})
        processed_values = [
            json.dumps(value) if isinstance(value, dict) else value
            for value in mean_results.values()
        ]
        self.sheets[scenario].append([evaluation_name] + processed_values)
        # Ensure the raw_result directory exists
        raw_result_dir = os.path.join(self.path, 'raw_result')
        os.makedirs(raw_result_dir, exist_ok=True)

        # Save the Excel file
        self.wb.save(os.path.join(self.path, 'evaluation_results.xlsx'))

        # Save the results as a pickle file in the raw_result directory
        with open(os.path.join(raw_result_dir, f'{evaluation_name}_{scenario}_results.pkl'), 'wb') as f:
            pickle.dump(results, f)
        
        # Move the created video to the current directory
        if video_name is not None:
            os.rename(video_name, os.path.join(self.video_path, f'{evaluation_name}_{scenario}_visualization.gif'))
        shutil.rmtree(video_name, ignore_errors=True)

    
    def _init_metrics(self, results):
        if self.metrics is None:
            self.metrics = [key for key in results.keys() if key.startswith('mean')]
            self.metrics.extend(self.additional_metrics)
            for scenario in self.scenarios:
                self.sheets[scenario].append(['Evaluation'] + self.metrics)