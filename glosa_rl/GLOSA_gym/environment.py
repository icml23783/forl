"""Base SUMO GLOSA environment implementation."""
import ast
import configparser
import logging
import os
import random
import torch
from typing import Any, List, Optional, Tuple, Union, Callable
from typing import Dict as DictType

import numpy as np
import libsumo as traci
from gymnasium import Env
from gymnasium.spaces import Box, Dict, Discrete
from typing import Dict as DictType

from GLOSA_gym.action import ActionDefinition, TlActionDefinition
from GLOSA_gym.observation import VehicleObserver
from GLOSA_gym.simulation_tracker import TlTracker, AgentTracker
from GLOSA_gym.helpers import configure_sumo
from GLOSA_gym.helpers import zeros_observation, randomize_traffic, set_sumo_begin_time, add_vehicle_to_route_file, create_random_traffic
from GLOSA_gym.centralized_observation import CentralizedVehicleObserver
logger = logging.getLogger(__name__)

from stable_baselines3 import PPO
from abc import ABC

class BaseGlosaEnv(Env, ABC):
    """Core SUMO environment: setup, stepping, teardown."""

    def __init__(
        self,
        config: configparser.ConfigParser,
        sumo_path: str,
        experiment_name: str,
        env_num: int = 0,
        add_ego: bool = False,   
        evaluator: Optional[Callable] = None,
        benchmark_reward: Optional[DictType[str, float]] = None,
        **kwargs
    ):
        super().__init__()
        self.config = config
        self.sumo_path = sumo_path
        self.experiment_name = experiment_name
        self.env_num = env_num
        self.evaluator = evaluator
        self.benchmark_reward = benchmark_reward
        self.add_ego = add_ego
        self.SIMULATION_TYPE = "ego_based" if add_ego else "time_based"

        # common trackers
        self.tl_tracker = TlTracker()
        self.agent_manager = AgentTracker(config, self.tl_tracker, add_ego=add_ego)

        # load params and seed
        self._load_simulation_params()

    def _load_simulation_params(self):
        sim = self.config['Simulation']
        self.min_start_time = sim.getint('min_start_time')
        self.max_start_time = sim.getint('max_start_time')
        self.inflow_time = sim.getint('inflow_time')
        self.step_length = sim.getfloat('step_length')
        self.episode_length = sim.getint('episode_length')
        self.seed = sim.getint('seed') + self.env_num
        random.seed(self.seed)
        np.random.seed(self.seed)
        self.emission_class = sim.get('vehicle_type')
        assert self.emission_class in ['bev', 'ice'], "Emission class must be 'bev' or 'ice'"
        self.ego_routes = ast.literal_eval(sim.get('ego_routes'))
        self.random_traffic = sim.getboolean('random_traffic')
        self.min_traffic = sim.getint('min_traffic_demand')
        self.max_traffic = sim.getint('max_traffic_demand')
        if self.add_ego:
            self.ego_routes = ast.literal_eval(sim.get('ego_routes'))

        # multi-agent params    
        multi_agent = self.config['Multi_Agent']
        self.min_penetration_rate = multi_agent.getfloat('min_penetration_rate')
        self.max_penetration_rate = multi_agent.getfloat('max_penetration_rate')
        self.max_agents = multi_agent.getint('max_agents')

    def reset(
        self,
        *,
        start_time: Optional[int] = None,
        v2x_penetration: Optional[float] = None,
        traffic_demand: Optional[int] = None,
        intervention_vehicles: Optional[int] = 0,
        **kwargs
    ) -> Tuple[Any, DictType[str, Any]]:
        if self.random_traffic:
            self.episode_start_time = self.inflow_time
            self.simulation_start_time = 0
            if traffic_demand is None:
                demand = random.randint(self.min_traffic, self.max_traffic)
                create_random_traffic(self.sumo_path, 'training.rou.xml', demand, self.episode_length, self.episode_start_time)
                route_file = 'training.rou.xml'
                self.in_evaluation = False
            else:
                self.in_evaluation = True
                route_file = f'evaluation_{traffic_demand}.rou.xml'
        else:
            if start_time is None:
                self.episode_start_time = random.randint(self.min_start_time, self.max_start_time)
                randomize_traffic(self.sumo_path, 'training.rou.xml', training_enter_std=15)
                route_file = 'training.rou.xml'
                self.in_evaluation = False  
            else:
                self.episode_start_time = start_time
                route_file = f'evaluation.rou.xml'
                self.in_evaluation = True
            self.simulation_start_time = self.episode_start_time - self.inflow_time

        if v2x_penetration is None:
            self.penetration_rate = random.randint(self.min_penetration_rate, self.max_penetration_rate)
        else:
            self.penetration_rate = v2x_penetration

        if self.add_ego:
            add_vehicle_to_route_file(
                route_file=os.path.join(self.sumo_path, 'training.rou.xml'),
                vehicle_id='ego',
                route=random.choice(self.ego_routes),
                depart_time=self.episode_start_time,
            )
        if self.number_intervention_vehicles > 0:
            for i in range(self.number_intervention_vehicles):
                add_vehicle_to_route_file(
                    route_file=os.path.join(self.sumo_path, 'training.rou.xml'),
                    vehicle_id=f'intervention_{i}',
                    route=random.choice(self.intervention_routes),
                    depart_time=self.episode_start_time,
                    intervention=True
                )
        # start SUMO
        self._start_sumo(route_file)
        # reset trackers/observers
        self.tl_tracker.reset()
        self.agent_manager.reset(self.penetration_rate)
        # empty state
        self.state = self.empty_state
        self.simulation_time = self.simulation_start_time
        return self.state, {}

    def _start_sumo(self, route_file):
        self._sumo_cmd = configure_sumo(
            sumo_path=self.sumo_path,
            net_file='net.net.xml',
            route_file=route_file,
            begin_time=self.simulation_start_time,
            seed=self.seed,
        )
        traci.start(self._sumo_cmd)

    def _simulation_step(self):
        traci.simulation.step()
        self.simulation_time = traci.simulation.getTime()
        self.tl_tracker.update()
        self.agent_manager.update_agents()
        return self._check_done()

    def _cleanup(self):
        traci.close()

    def step(self, action: Any) -> Tuple[Any, float, bool, bool, DictType[str, Any]]:
        # wait until ready
        while not self._ready_to_step():
            self._simulation_step()
        # process actions and advance
        self._process_actions(action)
        done = self._simulation_step()
        # update state and reward
        if done:
            self._cleanup()
        else:
            self.evaluator.update(self) if self.in_evaluation else None
            self._update_state()
        return self.state, self.reward, done, False, {'individual_rewards': self.individual_rewards}

    def _update_state(self):
        self.observer.get_state()
        self.observer.get_reward()
        self.state = self.observer.return_state()
        self.reward, self.individual_rewards = self.observer.return_reward()
    
    def _ready_to_step(self) -> bool:
        if self.add_ego:
            return 'ego' in traci.vehicle.getIDList()
        else:
            return self.simulation_time >= self.episode_start_time
    
    def _check_done(self) -> bool:
        episode_length_done = self.simulation_time >= self.episode_start_time + self.episode_length
        if self.add_ego:
            ego_finished = 'ego' not in self.agent_manager.agents.keys()
            return ego_finished or episode_length_done
        else:
            return episode_length_done
        
    def _create_observation_space(self, depth_observation: bool=True) -> None:
        """Create observation space for the environment."""
        self.states_dict = self.observer.states
        self.state_multiplier_dict = self.observer.multiplier_dict

        self.observation_space = Dict(
            {
                key: Box(low=-np.inf, high=np.inf, shape=self.state_multiplier_dict[key], dtype=np.float32)
                for key in self.states_dict
            }
        )

        self._save_env_information()

    def _save_env_information(self) -> None:
        """Save environment information for feature extractors."""
        env_information = {
            "states_dict": self.states_dict,
            "multiplier_dict": self.state_multiplier_dict,
        }
        env_information_path = os.path.join(os.path.dirname(self.sumo_path), "env_information.npy")
        np.save(env_information_path, env_information)
    
    def get_sumo_path(self) -> str:
        return self.sumo_path
    
    def _process_actions(self, action):
        raise NotImplementedError("Subclasses must implement this method")

class DecentralizedGlosaEnv(BaseGlosaEnv):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.POLICY_TYPE = 'decentralized'
        if self.add_ego:
            self.observer = VehicleObserver(self.config, self.tl_tracker, self.agent_manager, vehicle_id='ego')
        else:
            self.observer = CentralizedVehicleObserver(self.config, self.tl_tracker, self.agent_manager)
        
        self._create_observation_space()
        self.empty_state = zeros_observation(self.observation_space)
        
        self.action_definition = ActionDefinition(self.config)
        self.action_space = Box(low=-1, high=1) # each vehicle has its own policy
        self.agent_policy: PPO = None
    
    def _process_actions(self, action):
        if self.add_ego:
            self.action_definition.set_action(action)
        
        self._execute_actions_nonlearners()
    
    def _execute_actions_nonlearners(self):
        self.agent_manager.update_agents()
        # Get states for all agents
        # Update state for each agent's observer
        for agent_id, agent_items in self.agent_manager.agents.items():
            if agent_id != 'ego':
                agent_items['observer'].get_state()
        
        # Batch predict actions
        states = []
        for agent_id, agent_items in self.agent_manager.agents.items():
            if agent_id != 'ego':
                current_state = agent_items['observer'].return_state()
                current_state['id'] = agent_id
                states.append(current_state)
        if states:  # Only predict if there are agents
            if self.agent_policy is None:
                logger.warning("Agent policy is not set, using random actions this is fine for the benchmark but not for training. Action of 1 will be set for all agents.")
                actions = [1 for _ in states]
                predicted_phases_info = [None for _ in states]
            else:
                try:
                    merged_state = {feature: [] for feature in self.agent_policy.agent.observation_space.keys()}
                except:
                    merged_state = {feature: [] for feature in self.agent_policy.observation_space.keys()}
                for vehicle_state in states:
                    for feature in vehicle_state.keys():
                        if feature in merged_state:
                            merged_state[feature].append(vehicle_state[feature])
                actions, predicted_phases_info = self.agent_policy.predict(observation=merged_state, deterministic=True)
            
            # Apply actions to each agent
            non_ego_agents = [agent_id for agent_id in self.agent_manager.agents.keys() if agent_id != 'ego']
            if predicted_phases_info is None:
                predicted_phases_info = [[] for _ in non_ego_agents]
            for agent_id, action, predicted_phase_info in zip(non_ego_agents, actions, predicted_phases_info):
                self.action_definition.set_action(action, agent_id)
                self.agent_manager.agents[agent_id]['observer'].current_action = action
                self.agent_manager.agents[agent_id]['current_action'] = action  
                self.agent_manager.agents[agent_id]['predicted_phases_info'] = predicted_phase_info


    def load_policy(self, policy_path: str):
        self.agent_policy = PPO.load(policy_path)

class CentralizedGlosaEnv(BaseGlosaEnv):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.POLICY_TYPE = 'centralized'
        self.observer = CentralizedVehicleObserver(self.config, self.tl_tracker, self.agent_manager)
        self._create_observation_space(depth_observation=False)
        self.empty_state = zeros_observation(self.observation_space)
        self._save_env_information()

        self.max_agents = self.config.getint("RL-Observation", "raw_traffic_max_vehicles")

        self.action_definition = ActionDefinition(self.config)
        self.action_space = Box(low=-1, high=1, shape=(self.max_agents,)) # all vehicles are controlled by the same policy
    
    def step(self, action: np.ndarray) -> Tuple[Any, float, bool, bool, Dict]:
        self.state, self.reward, done, truncation, info = super().step(action)
        self.current_id_mapping = self.state['id_mapping'] # keep track of the id mapping to properly set the actions in the next step
        self.state['id'] = [agent_id for agent_id in self.agent_manager.agents.keys()] # add the id to the state, mainly used for the behavior cloning from model based policy
        return self.state, self.reward, done, truncation, info 

    def reset(self, **kwargs) -> Tuple[Any, DictType[str, Any]]:
        self.state, info = super().reset(**kwargs)
        self.state['id'] = [agent_id for agent_id in self.agent_manager.agents.keys()]
        if hasattr(self, 'current_id_mapping'):
            del self.current_id_mapping # delete the id mapping to avoid setting action from old episode
        return self.state, {}

    def _process_actions(self, action: np.ndarray) -> None:
        if len(action.shape) == 2:
            action = action.squeeze(0)
        if hasattr(self, 'current_id_mapping'):
            action = action * self.current_id_mapping
            filtered_actions = action[action != 0]
            for vehicle_id, action in zip(self.agent_manager.agents.keys(), filtered_actions):
                self.action_definition.set_action(action, vehicle_id)

class ImSUMOEnv(CentralizedGlosaEnv):
    """
    This class inherits the MaTLGLOSAEnv class and adapts it to control both, traffic light and the vehicles with one policy.
    """
    def __init__(self, config: configparser.ConfigParser, sumo_path: str, experiment_name: str, env_num: int = 0, evaluator: Optional[Callable] = None, benchmark_reward: Optional[DictType[str, float]] = None):
        super().__init__(config, sumo_path, experiment_name, env_num, evaluator, benchmark_reward)  
        assert config.get('RL-Agent', 'observation_type') == 'raw_encoder', 'Currently only raw_encoder observation type is supported'
        assert config.getboolean('RL-Observation', 'current_tl_action') == True, 'In the IM setting the current tl action must be used'
        self.observer = CentralizedVehicleObserver(config=config, tl_info_manager=None, vehicle_info_manager=self.agent_tracker)
        self._create_observation_space(depth_observation=False)
        self.empty_state = zeros_observation(self.observation_space)
        self._save_env_information()
        self.tl_action_definition = TlActionDefinition(self.observer.tl_id)
        self.action_space = Dict({
            'vehicles': Box(low=-1, high=1, shape=(50,)),
            'tl': Discrete(self.observer.num_phases)
        })
    
    def step(self, action: DictType[str, Any]) -> Tuple[List[float], float, bool, bool, DictType[str, Any]]:
        truncation = False
        info = {}

        while True:
            # Wait for the inflow time to pass
            if traci.simulation.getTime() >= self.begin_time:
                break
            self._simulation_step()
        
        done = self._process_simulation_step(action)
        
        # update the evaluator if present
        if self.evaluator:
            self.evaluator.update(self.reward, current_agents=list(self.agent_tracker.agents.keys()))

        if self.simulation_time >= self.begin_time + self.episode_length:
            done = True
            self._cleanup()
        
        self.current_id_mapping = self.state['id_mapping']
        return self.state, self.reward, done, truncation, info
    
    def _process_simulation_step(self, actions) -> bool:
        """
        In this centralized IM setting the agent returns a dict with the traffic light action and the vehicle actions
        """
        # Get the relevant actions out of the actions and the id mapping
        assert 'vehicles' in actions and 'tl' in actions, 'In the IM setting the agent must return a dict with the traffic light action and the vehicle actions'
        # Set the vehicle actions
        vehicle_actions = actions['vehicles']
        if len(vehicle_actions.shape) == 2:
            vehicle_actions = vehicle_actions.squeeze(0)
        if hasattr(self, 'current_id_mapping'):
            vehicle_actions = vehicle_actions * self.current_id_mapping
            filtered_actions = vehicle_actions[vehicle_actions != 0]
            for vehicle_id, action in zip(self.agent_tracker.agents.keys(), filtered_actions):
                self.action_definition.set_action(action, vehicle_id)
        # Set the traffic light action
        traffic_light_action = actions['tl']
        self.tl_action_definition._set_green_phase(traffic_light_action)
        # TODO: Add possible logic for the red and yellow phase as well as logic that the traffic light is only set every n seconds

        # set the current action as observation for the next action decision
        self.observer.current_tl_action = traffic_light_action

        self._simulation_step()
        self._update_simulation_state()
        return False
    
    def reset(self, **kwargs) -> Tuple[List[float], DictType[str, Any]]:
        self.current_tl_action = -1 
        return super().reset(**kwargs)