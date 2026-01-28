import os
import ast
import json
from typing import Dict, Any, Tuple, List, Callable, Optional, Union

import configparser
import libsumo as traci
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import torch
from openpyxl import Workbook
from stable_baselines3 import A2C, PPO, SAC
import math

from GLOSA_gym.environment import CentralizedGlosaEnv, DecentralizedGlosaEnv
from GLOSA_gym.environment_utils import TlsXGlosaWrapper
from agents.wrappers import DecentralizedWrapper

class Evaluator:
    def __init__(self, config: configparser.ConfigParser):
        """
        Initializes the evaluation utility for a traffic light.

        Args:
            tl_id (str): The identifier for the traffic light.
            post_tl_duration (int, optional): The duration after the traffic light changes state. Defaults to 10.
            num_actions (int, optional): The number of actions the traffic light agent predicts. Defaults to 1 for normal rl-training.
        """
        self.vehicles = {} # keeps thack of all vehicles
        self.reward_sum = 0
        self.glosa_edges = config.get('Simulation', 'glosa_edges').split(' ')
        self.initialized = False

    def update(self, env: Optional[Any] = None):
        if not self.initialized:
            self._initialize(env)
        # self.reward_sum += env.reward

        # create a dictionary with all vehicles and their type
        current_agents = list(env.agent_manager.agents.keys())
        all_vehicles = traci.vehicle.getIDList()
        agent_information = {k: 'no_agent' for k in all_vehicles}
        if current_agents is not None:
            for agent in current_agents:
                agent_information[agent] = 'agent'
        
        for vehicle in all_vehicles:
            if traci.vehicle.getRoadID(vehicle) not in self.glosa_edges:
                continue
                
            # Initialize vehicle data if not exists
            if vehicle not in self.vehicles:
                self.vehicles[vehicle] = {
                    'waiting_time': 0,
                    'travel_time': 0,
                    'co2_emissions': 0,
                    'type': agent_information[vehicle]
                }
            else:
                # update the type of the vehicle
                self.vehicles[vehicle]['type'] = agent_information[vehicle]
            
            # Update vehicle metrics
            self.vehicles[vehicle]['travel_time'] += 1
            
            # Handle CO2 emissions (convert from mg to g)
            co2_emissions = max(0, traci.vehicle.getCO2Emission(vehicle))
            self.vehicles[vehicle]['co2_emissions'] += co2_emissions / 1e3
            
            # Update waiting time if vehicle is nearly stopped
            if traci.vehicle.getSpeed(vehicle) < 0.1:
                self.vehicles[vehicle]['waiting_time'] += 1

        action_information = {}
        predicted_phases_info = {}
        for vehicle in env.agent_manager.agents.keys():
            if 'current_action' in env.agent_manager.agents[vehicle]:
                action_information[vehicle] = env.agent_manager.agents[vehicle]['current_action']
            else:
                action_information[vehicle] = 100
            if 'predicted_phases_info' in env.agent_manager.agents[vehicle]:
                predicted_phases_info[vehicle] = env.agent_manager.agents[vehicle]['predicted_phases_info']
            else:
                predicted_phases_info[vehicle] = ['nan']
        
        self.tl_evaluator.update(self.vehicles, action_information, predicted_phases_info, traci.simulation.getTime())

    def create_summary(self) -> Dict[str, Any]:
        """
        Creates a summary of the evaluation metrics for the current episode and splits them into ego, agent (which includes the ego), and no agents.
        """
        ego_vehicles = [vehicle for vehicle in self.vehicles if self.vehicles[vehicle]['type'] == 'ego']
        agent_vehicles = [vehicle for vehicle in self.vehicles if self.vehicles[vehicle]['type'] in ['agent', 'ego']]
        no_agent_vehicles = [vehicle for vehicle in self.vehicles if self.vehicles[vehicle]['type'] == 'no_agent']

        results = {}

        for vehicle_type, vehicle_list in zip(['ego', 'agent', 'no_agent'], [ego_vehicles, agent_vehicles, no_agent_vehicles]):
            if vehicle_list:
                sum_waiting_time = sum(self.vehicles[vehicle]['waiting_time'] for vehicle in vehicle_list)
                sum_travel_time = sum(self.vehicles[vehicle]['travel_time'] for vehicle in vehicle_list)
                sum_co2_emissions = sum(self.vehicles[vehicle]['co2_emissions'] for vehicle in vehicle_list)
                sum_vehicles = len(vehicle_list)
                mean_waiting_time = sum_waiting_time / sum_vehicles
                mean_travel_time = sum_travel_time / sum_vehicles
                mean_co2_emissions = sum_co2_emissions / sum_vehicles

                results.update({
                    f'{vehicle_type}/mean_waiting_time': mean_waiting_time,
                    f'{vehicle_type}/mean_travel_time': mean_travel_time,
                    f'{vehicle_type}/mean_co2_emissions': mean_co2_emissions,
                })
            else:
                results.update({
                    f'{vehicle_type}/mean_waiting_time': 0,
                    f'{vehicle_type}/mean_travel_time': 0,
                    f'{vehicle_type}/mean_co2_emissions': 0,
                })

        results.update({
            'reward': self.reward_sum
        })

        # Create the tl chart
        tl_chart = self.tl_evaluator.create_tlchart() # can be either a single fig or a list of figs    
        results['tl_chart'] = tl_chart

        # Reset the evaluation trackers for the next evaluation
        self._reset()
        return results

    def _reset(self):
        self.initialized = False
        del self.tl_evaluator
        self.vehicles = {}
        self.reward_sum = 0
    
    def _initialize(self, env):
        self.initialized = True
        if env.SIMULATION_TYPE == 'time_based':
            self.tl_evaluator = CentralizedTlEvaluator(
                traffic_light_id="J2",
                episode_length=env.episode_length
            )
        else:
            raise ValueError(f"Simulation type {env.SIMULATION_TYPE} not supported in the current version of the evaluator")


class EvaluationWriter:
    """
    Class to write the evaluation results to an excel file. Each result of a scenario is written to a new sheet.
    Within the sheet new evaluations are written as a new row.
    :param path: (str) parent path to the excel file
    :param config: (configparser.ConfigParser) configuration object
    """
    def __init__(self, path: str, config: configparser.ConfigParser):
        self.path = path
        self.wb = Workbook()
        # scenarios are constructed as a tuple of (iter, v2x_penetration) where iter is either the traffic demand in the case of random traffic or the start time other
        self.scenarios = self._get_scenarios(config)
        self.sheets = {}
        self.metrics = None
        for scenario in self.scenarios:
            # Creating a new sheet for each 
            self.sheets[scenario] = self.wb.create_sheet(title=f'Scenario_{scenario}')
    
    def _get_scenarios(self, config: configparser.ConfigParser) -> List[int]:
        """
        Get the scenarios to be evaluated.
        :param config: (configparser.ConfigParser) configuration object
        :return: (List[str]) list of scenarios
        """
        if config.getboolean('Simulation', 'random_traffic'):
            iter = ast.literal_eval(config.get('Evaluation', 'traffic_demands'))
        else: 
            iter = ast.literal_eval(config.get('Evaluation', 'starttimes'))
        if isinstance(iter, int):
            iter = [iter]
        v2x_penetrations = ast.literal_eval(config.get('Evaluation', 'v2x_penetrations'))   
        if isinstance(v2x_penetrations, int) or isinstance(v2x_penetrations, float):
            v2x_penetrations = [v2x_penetrations]
        scenarios = []
        for iter in iter:
            for v2x_penetration in v2x_penetrations:
                scenarios.append(str((iter, v2x_penetration)))
        return scenarios
    
    def write_evaluation(self, results: Dict[str, Dict[str, float]], evaluation_name: str, scenario: Tuple[int, int]):
        """
        Write the evaluation results to the excel file
        :param results: (Dict) evaluation results of each scenario
        :param evaluation_name: (str) name of the evalduation
        """
        if 'tl_chart' in results.keys():
            if isinstance(results['tl_chart'], list):
                for index, fig in enumerate(results['tl_chart']):
                    fig.write_html(os.path.join(self.path, f'{evaluation_name}_{scenario[0]}_{scenario[1]}_tl_chart_index{index}.html'))
                    # fig.write_image(os.path.join(self.path, f'{evaluation_name}_{scenario[0]}_{scenario[1]}_tl_chart_index{index}.pdf'))
            else:
                results['tl_chart'].write_html(os.path.join(self.path, f'{evaluation_name}_{scenario[0]}_{scenario[1]}_tl_chart.html'))
                # results['tl_chart'].write_image(os.path.join(self.path, f'{evaluation_name}_{scenario[0]}_{scenario[1]}_tl_chart.pdf'))
        results.pop('tl_chart')

        self._init_metrics(results)
        processed_values = [
            json.dumps(value) if isinstance(value, dict) else value
            for value in results.values()   
        ]
        self.sheets[str(scenario)].append([evaluation_name] + processed_values)

        # Save the Excel file
        print(f'Saving evaluation results to {os.path.join(self.path, "evaluation_results.xlsx")}')
        self.wb.save(os.path.join(self.path, 'evaluation_results.xlsx'))

    
    def _init_metrics(self, results):
        """
        Initialize the metrics to be written to the excel file.
        :param results: (Dict) evaluation results of each scenario
        """
        if self.metrics is None:
            self.metrics = [key for key in results.keys()]
            for scenario in self.scenarios:
                self.sheets[str(scenario)].append(['Evaluation'] + self.metrics)

class CentralizedTlEvaluator:
    def __init__(self, traffic_light_id: str, episode_length: int, post_tl_distance: int = 25):
        self.trajectories = {'agents': {}, 'non_agents': {}}
        self.traffic_light_id = traffic_light_id
        self.tls = {}
        self.episode_length = episode_length
        self.start_time = traci.simulation.getTime()
        logic = traci.trafficlight.getAllProgramLogics(self.traffic_light_id)[0]
        first_phase = logic.phases[0]
        self.locked_indexes_dict = {0: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 2, 7: 2, 8: 2, 9: 3, 10: 3, 11: 3}
        self.inverted_locked_indexes_dict = {0: [0, 1, 2], 1: [3, 4, 5], 2: [6, 7, 8], 3: [9, 10, 11]}
        self.num_indexes = len(first_phase.state)
        self.get_tl_info()
        self.post_tl_distance = post_tl_distance # the distance we also want to track the vehicles after the traffic light

    def get_tl_info(self):
        """
        Get the information of the tls
        """ 
        self.tls['phases'] = {}
        for index in range(self.num_indexes):
            #tl_phases = get_tl_info_from_tlid(self.traffic_light_id, index, self.episode_length)
            self.tls['phases'][index] = []# tl_phases

    def update(self, vehicle_information: Dict[str, Any], action_information: Dict[str, float], predicted_phases_info: Dict[str, List[str]], timestep: int):
        """
        Add the trajectory information of the vehicles to their respective categories.
        
        Args:
            vehicle_information (Dict[str, Any]): Dictionary containing vehicle data
            timestep (int): Current simulation timestep
        """
        def get_trajectory_distance(vehicle_id: str) -> Tuple[Optional[int], Optional[float]]:
            """
            Get the next traffic light index and distance for a vehicle.
            
            Args:
                vehicle_id (str): ID of the vehicle to check
                
            Returns:
                Tuple[Optional[int], Optional[float]]: Traffic light index and distance, or (None, None) if not found
            """
            if vehicle_id not in traci.vehicle.getIDList():
                return None, None
                
            next_tls_list = traci.vehicle.getNextTLS(vehicle_id)
            if not next_tls_list or next_tls_list[0][0] != self.traffic_light_id:
                return None, None
                
            next_tls = next_tls_list[0]
            return next_tls[1], next_tls[2]  # index, distance
            
        def update_trajectory(vehicle_id: str, trajectories_dict: Dict[str, Dict], action_information: Dict[str, float], predicted_phases_info: Dict[str, List[str]]) -> None:
            """
            Update trajectory information for a single vehicle.
            
            Args:
                vehicle_id (str): ID of the vehicle to update
                trajectories_dict (Dict[str, Dict]): Dictionary to store trajectory data
            """
            if vehicle_id not in trajectories_dict:
                trajectories_dict[vehicle_id] = {}
                
            index, distance = get_trajectory_distance(vehicle_id)
            if index is None:
                return
                
            if vehicle_id in traci.vehicle.getIDList():
                trajectories_dict[vehicle_id][timestep] = {
                    'distance': distance,
                    'index': self.locked_indexes_dict[index],
                    'acceleration': traci.vehicle.getAcceleration(vehicle_id),
                    'speed': traci.vehicle.getSpeed(vehicle_id),
                    'distance_driven_tl': traci.vehicle.getDistance(vehicle_id),
                    'current_co2_emissions': traci.vehicle.getCO2Emission(vehicle_id)/1e3, # convert from mg to g
                }
                if vehicle_id in action_information:
                    trajectories_dict[vehicle_id][timestep]['action'] = float(action_information[vehicle_id])
                if vehicle_id in predicted_phases_info:
                    trajectories_dict[vehicle_id][timestep]['predicted_phases_info'] = predicted_phases_info[vehicle_id]
        # Update the current information of the traffic light
        current_state = traci.trafficlight.getRedYellowGreenState(self.traffic_light_id)
        for index, phase in enumerate(current_state):
            self.tls['phases'][index].append(phase)
        
        # Update trajectories for each vehicle based on type
        for vehicle_id, data in vehicle_information.items():
            if data['type'] == 'agent':
                update_trajectory(vehicle_id, self.trajectories['agents'], action_information, predicted_phases_info)
            elif data['type'] == 'no_agent':
                update_trajectory(vehicle_id, self.trajectories['non_agents'], action_information, predicted_phases_info)
        
        # Update trajectories for vehicles after the traffic light
        for trajectories in [self.trajectories['agents'], self.trajectories['non_agents']]:
            for vehicle_id in trajectories.keys():
                if vehicle_id in traci.vehicle.getIDList():
                    last_timestep_added = list(trajectories[vehicle_id].keys())[-1]
                    if last_timestep_added != timestep: # the vehicle does not approach the tl anymore
                        total_distance_driven = traci.vehicle.getDistance(vehicle_id)
                        distance_since_tl = total_distance_driven - trajectories[vehicle_id][last_timestep_added]['distance_driven_tl']
                        if distance_since_tl < self.post_tl_distance:
                            trajectories[vehicle_id][timestep] = {
                                'distance': - distance_since_tl,
                                'index': trajectories[vehicle_id][last_timestep_added]['index'],
                                'acceleration': traci.vehicle.getAcceleration(vehicle_id),
                                'speed': traci.vehicle.getSpeed(vehicle_id),
                                'distance_driven_tl': trajectories[vehicle_id][last_timestep_added]['distance_driven_tl'],
                                'current_co2_emissions': traci.vehicle.getCO2Emission(vehicle_id)/1e3, # convert from mg to g
                            } 

    def create_tlchart(self):
        """
        Create an interactive chart visualizing traffic light phases and vehicle trajectories.
        
        The chart shows traffic light phases as horizontal lines with color-coded states,
        and vehicle trajectories as lines showing their distance over time.
        
        Args:
            start_time (int): The simulation start time to normalize the time 
            end_time (int): The simulation end time to normalize the time
        """
        # Delete the trajectories of a vehicle if it appears in both categories
        for vehicle_id in list(self.trajectories['agents'].keys()):
            if vehicle_id in self.trajectories['non_agents']:
                del self.trajectories['non_agents'][vehicle_id]
        start_time = self.start_time
        end_time = self.start_time + self.episode_length
        figs = []
        for index in self.inverted_locked_indexes_dict.keys():
            # Initialize the layout with better styling
            layout = go.Layout(
                title=f"Traffic Light and Vehicle Trajectory Visualization Index {index}",
                xaxis=dict(title='Time (HH:MM:SS)', gridcolor='lightgray'),
                yaxis=dict(title='Distance (m)', gridcolor='lightgray'),
                plot_bgcolor='white',
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            fig = go.Figure(layout=layout)
            
            # Color mapping for traffic light phases
            color_map = {'r': 'red', 'Y': 'yellow', 'G': 'green', 'g': 'green'}
            
            # Add the horizontal traffic light phase lines to the chart
            phases = self.tls['phases'][self.inverted_locked_indexes_dict[index][0]]
            distance = 0
            tl_time = self.start_time
            xs = np.linspace(tl_time, len(phases) + tl_time - 1, len(phases))
            df = pd.DataFrame({'x': xs, 'y': distance, 'color': phases})

            # Add a trace for each phase color
            for phase, color in color_map.items():
                mask = df.color == phase
                if mask.any():  # Only add if this phase exists
                    for x_chunk, y_chunk in split_on_gaps(xs[mask], df.y[mask], 2):
                        fig.add_scattergl(
                            x=x_chunk, 
                            y=y_chunk, 
                            line={'color': color, 'width': 3}, 
                            name=f"TL {self.traffic_light_id} - {phase}",
                            showlegend=False,#phase == list(color_map.keys())[0],
                            hoverinfo='text',
                            hovertext=[f"TL: {self.traffic_light_id}<br>Phase: {phase}<br>Distance: {distance}<br>Time: {x}" 
                                        for x in xs[mask]],
                            connectgaps=False
                        )
                
            # Define the function to add the trajectory lines with improved visualization
            def add_trajectory_lines(trajectories, index, color, name_prefix="", width=1.5, dash=None):
                for vehicle_id, data in trajectories.items():
                    if not data:  # Skip if no data for this vehicle
                        continue
                    
                    first_timestep = list(data.keys())[0]
                    if data[first_timestep]['index'] != index:
                        continue
                        
                    time_points = [i for i in data.keys()]
                    distance_data = [data[i]['distance'] for i in data.keys()]
                    
                    # Prepare hover data
                    hover_info = []
                    for i in data.keys():
                        entry = data[i]
                        hover_text = f"Vehicle: {vehicle_id}<br>Distance: {entry['distance']:.1f}m<br>Time: {i}s"
                        
                        # Add optional fields if they exist
                        if 'id' in entry: hover_text += f"<br>TL ID: {entry['id']}"
                        if 'index' in entry: hover_text += f"<br>TL Index: {entry['index']}"
                        if 'action' in entry: hover_text += f"<br>Action: {entry['action']:.2f}"
                        if 'acceleration' in entry: hover_text += f"<br>Acceleration: {entry['acceleration']:.2f}m/s²"
                        if 'speed' in entry: hover_text += f"<br>Speed: {entry['speed']:.2f}m/s"
                        if 'current_co2_emissions' in entry: hover_text += f"<br>CO2 Emissions: {entry['current_co2_emissions']:.2f}g"
                        if 'predicted_phases_info' in entry: hover_text += f"<br>Predicted Phases Info: {entry['predicted_phases_info']}"
                        hover_info.append(hover_text)
                    
                    # Determine line style based on vehicle type
                    line_color = 'pink' if vehicle_id == 'ego' else color
                    line_width = 3 if vehicle_id == 'ego' else width
                    
                    # Add the trajectory line
                    fig.add_scatter(
                        x=time_points,
                        y=distance_data,
                        mode='lines',
                        name=f"{name_prefix}{vehicle_id}",
                        showlegend=vehicle_id == 'ego' or vehicle_id == list(trajectories.keys())[0],  # Only show first of each type in legend
                        line={'color': line_color, 'width': line_width, 'dash': dash},
                        hoverinfo='text',
                        hovertext=hover_info
                    )
            
            # remove trajectries at that appear less than three times with positive distance
            for trajectories in [self.trajectories['agents'], self.trajectories['non_agents']]:
                for vehicle_id in list(trajectories.keys()):
                    distance_counter = sum(
                        1 for timestep in trajectories[vehicle_id]
                        if trajectories[vehicle_id][timestep]['distance'] > 0
                    )
                    if distance_counter < 3:
                        del trajectories[vehicle_id]

            # add the agent trajectories
            add_trajectory_lines(self.trajectories['agents'], index, 'blue', "GLOSA: ")

            # add the non-agent trajectories
            add_trajectory_lines(self.trajectories['non_agents'], index, 'grey', "Non-GLOSA: ", dash='dot')

            # Limit the plot to the end_time
            fig.update_xaxes(range=[start_time, end_time + 15])

            # Convert x-axis timestamps to HH:MM:SS format
            def format_time(x):
                seconds = int(x)
                hours = seconds // 3600
                minutes = (seconds % 3600) // 60
                secs = seconds % 60
                return f"{hours:02d}:{minutes:02d}:{secs:02d}"
            figs.append(fig)

        return figs


def split_on_gaps(xs: np.ndarray, ys: np.ndarray, max_gap: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Split arrays into chunks whenever the difference between consecutive xs exceeds max_gap.

    Returns a list of (x_chunk, y_chunk) tuples.
    """
    if len(xs) == 0:
        return []

    # compute gaps between consecutive x’s
    diffs = np.diff(xs)
    # indices where gap > threshold
    break_idxs = np.where(diffs > max_gap)[0]

    chunks = []
    start = 0
    for idx in break_idxs:
        end = idx + 1
        chunks.append((xs[start:end], ys[start:end]))
        start = end

    # final chunk
    chunks.append((xs[start:], ys[start:]))
    return chunks

def evaluate_episode(
    agent: Any,
    config: configparser.ConfigParser, 
    sumo_path: str, 
    experiment_name: str, 
    iter: int,
    v2x_penetration: int,
    evaluator: Evaluator, 
    benchmark_reward: Optional[float],
    env_num: int = 0,
    random_traffic: bool = False,
    tls_x_glosa: bool = False,
) -> Dict[str, Any]:
    """ 
    Evaluates a single episode of the agent in the given environment.

    Args:
        agent (Any): The agent to be evaluated.
        env_class (Any): The environment class to be used.
        config (configparser.ConfigParser): Configuration object.
        sumo_path (str): Path to the SUMO binary.
        experiment_name (str): Name of the experiment.
        start_time (int): Start time for the evaluation.
        evaluator (Optional[Callable]): Evaluator instance or callable.
        benchmark_reward (Optional[float]): Benchmark reward for the evaluation.
        predictor (Optional[Dict[str, nn.Module]]): Predictor model for the evaluation containing of a dictionary with the key 'predictor' and 'head'.

    Returns:
        Dict[str, Any]: Summary of the evaluation including total reward and other metrics.
    """
    # Create the environment
    env_class = CentralizedGlosaEnv if config.getboolean('Simulation', 'centralized', fallback=False) else DecentralizedGlosaEnv
    env = env_class(
        config=config,
        sumo_path=sumo_path,
        experiment_name=experiment_name,
        env_num=env_num,
        evaluator=evaluator,
        benchmark_reward=benchmark_reward,
    )

    # set the policy also for the non learners
    if hasattr(env, 'agent_policy'):
        env.agent_policy = agent

    # Set the agent tracker to the agent tracker of the env to the agent
    if hasattr(agent, 'set_tl_tracker'):
        try:
            agent.unwrapped.set_tl_tracker(env.tl_tracker)
        except:
            agent.set_tl_tracker(env.tl_tracker)

    if tls_x_glosa:
        env = TlsXGlosaWrapper(env, config)

    # Set the multi agent policy if the env has multiple agents
    if env_class == DecentralizedGlosaEnv:
        env.agent_policy = DecentralizedWrapper(agent)
    
    if random_traffic:
        traffic_demand = iter
        state, _ = env.reset(**{'traffic_demand': traffic_demand, 'v2x_penetration': v2x_penetration})
    else:
        start_time = iter
        state, _ = env.reset(**{'start_time': start_time, 'v2x_penetration': v2x_penetration})
    # Convert state features to tensors, excluding 'id' field
    state = {
        feature: torch.tensor(value).unsqueeze(0) if feature != 'id' else value
        for feature, value in state.items()
    }

    # Remove features that are not in the observation space
    state = {feature: value for feature, value in state.items() if feature in env.observation_space.keys()}

    done = False
    total_reward = 0

    # Initialize the progress bar
    step_count = 0
    while not done:
        print(f'\r Simulation at {traci.simulation.getTime()} seconds', end='')
        if env_class == DecentralizedGlosaEnv:
            action = env.action_space.sample()
        else:
            action, _ = agent.predict(observation=state, deterministic=True)
        step_results = env.step(action)
        next_state, reward, done, truncation, info = step_results
        total_reward += reward
        state = next_state
        step_count += 1

    env.close()

    # evaluate the prediction accuracy
    if tls_x_glosa:
        acc_results = {k: [] for k in range(len(env.action_storage[0]))}
        complete_acc_results = []
        for h in range(len(env.action_storage[0])):
            for i in range(len(env.action_storage)-h):
                if env.action_storage[i][h] == env.action_storage[i+h][0]:
                    acc_results[h].append(1)
                else:
                    acc_results[h].append(0)
        mean_acc_results = {k: np.mean(v) for k, v in acc_results.items()}

        print(mean_acc_results)

    evaluation_summary = evaluator.create_summary()
    evaluation_summary['prediction_accuracy'] = mean_acc_results if tls_x_glosa else None
    
    evaluation_summary['total_reward'] = total_reward

    return evaluation_summary
