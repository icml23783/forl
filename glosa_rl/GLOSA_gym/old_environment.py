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

from GLOSA_gym.action import ActionDefinition, TlActionDefinition
from GLOSA_gym.observation import VehicleObserver
from GLOSA_gym.simulation_tracker import TlTracker, AgentTracker
from GLOSA_gym.helpers import configure_sumo
from GLOSA_gym.helpers import zeros_observation, randomize_traffic, set_sumo_begin_time, add_vehicle_to_route_file, create_random_traffic
from GLOSA_gym.centralized_observation import CentralizedVehicleObserver
logger = logging.getLogger(__name__)

from stable_baselines3 import PPO
    

class BaseGlosaEnv(Env):
    """A SUMO-based environment for Green Light Optimal Speed Advisory (GLOSA) systems.
    
    This environment provides a common interface for both RL and classic GLOSA agents
    to interact with a SUMO traffic simulation. It handles vehicle generation, traffic
    light control, and state/reward calculations.

    Attributes:
        env_num (int): Unique identifier for this environment instance
        experiment_name (str): Name of the current experiment
        config (configparser.ConfigParser): Configuration parameters
        sumo_path (str): Path to SUMO configuration files
        benchmark_reward (Optional[Dict]): Benchmark rewards for evaluation
        evaluator (Any): Optional evaluator object for assessment
        step_length (int): Simulation step length in seconds
        emission_class (str): Vehicle emission type ('bev' or 'ice')
        action_space (Box): Continuous action space for the agent
        observation_space (Dict): State space definition
    """

    def __init__(
        self,
        config: configparser.ConfigParser,
        sumo_path: str,
        experiment_name: str,
        env_num: int = 0,
        evaluator: Optional[Callable] = None,
        benchmark_reward: Optional[DictType[str, float]] = None,
    ) -> None:
        """Initialize the SUMO GLOSA environment."""
        super().__init__()

        # Environment identification
        self.env_num = env_num
        self.experiment_name = experiment_name
        
        # Core configuration
        self.config = config
        self.sumo_path = sumo_path
        self.benchmark_reward = benchmark_reward
        self.evaluator = evaluator
        
        # Initialize simulation parameters
        self.min_start_time = self.config.getint("Simulation", "min_start_time")
        self.max_start_time = self.config.getint("Simulation", "max_start_time")
        self.inflow_time = self.config.getint("Simulation", "inflow_time")
        self.step_length = self.config.getfloat('Simulation', 'step_length')
        self.simulation_time = 0
        # Set random seeds
        self.seed = self.config.getint("Simulation", "seed") + self.env_num
        random.seed(self.seed)
        np.random.seed(self.seed)

        # Initialize vehicle configuration
        self.emission_class = self.config.get('Simulation', 'vehicle_type')
        if self.emission_class not in ['bev', 'ice']:
            raise ValueError('Emission class must be either "bev" or "ice"')

        self.action_definition = ActionDefinition(self.config)
        self.reward_weights = {
            option: self.config.getfloat('Reward', option)
            for option in self.config.options('Reward')
        }

        # Initialize observers
        self.tl_tracker = TlTracker()
        self.agent_tracker = AgentTracker(config, self.tl_tracker)
        self.observer = VehicleObserver(
            config=self.config,
            tl_info_manager=self.tl_tracker,
            vehicle_info_manager=self.agent_tracker,
            vehicle_id='ego'
        )
        self.vehicle_information = {}

        # Initialize spaces
        self.action_space = Box(low=-1, high=1, shape=(1,))
        self._create_observation_space()
        self.empty_state = zeros_observation(self.observation_space)

        # Get the ego routes
        self.ego_routes = ast.literal_eval(self.config.get('Simulation', 'ego_routes'))

        # Get the bounding parameters for the sumo simulation
        self.random_traffic = self.config.getboolean('Simulation', 'random_traffic')
        self.min_traffic_demand = self.config.getint('Simulation', 'min_traffic_demand') # used in the random traffic generation
        self.max_traffic_demand = self.config.getint('Simulation', 'max_traffic_demand') # used in the random traffic generation
        self.min_start_time = self.config.getint('Simulation', 'min_start_time') # used in the real traffic scenarios
        self.max_start_time = self.config.getint('Simulation', 'max_start_time') # used in the real traffic scenarios
        self.episode_length = self.config.getint('Simulation', 'episode_length')

    def step(self, action: float) -> Tuple[List[float], float, bool, DictType[str, Any]]:
        """Execute one time step in the environment."""
        truncation = False
        info = {}

        self.observer.current_action = action
        self.observer.action_deque.append(action)

        while True:
            # Wait for ego vehicle to appear in simulation
            if not self._is_ego_vehicle_present():
                self._simulation_step()
                continue

            # Process simulation step
            done = self._process_simulation_step(action)
            
            # Update evaluator if present
            if self.evaluator:
                self.evaluator.update(self.reward, current_agents=list(self.agent_tracker.agents.keys()))

            # Check simulation end conditions
            if not self._is_ego_vehicle_valid():
                done = True
                self._cleanup()
                
            # self._check_states()
            #if done:
            #    print(single_reward)
            return self.state, self.reward, done, truncation, info

    def reset(self, **kwargs) -> Tuple[List[float], DictType[str, Any]]:
        """Reset the environment to start a new episode."""
        # Initialize episode parameters
        start_time = kwargs.get('start_time', None)
        evaluation = self._initialize_episode(start_time)
        route_file = 'evaluation.rou.xml' if evaluation else 'training.rou.xml'

        # Prepare traffic and add ego vehicle
        self._prepare_traffic(evaluation, route_file)
        if kwargs.get('add_ego_vehicle', True):
            self._add_ego_vehicle(route_file)

        # Start SUMO simulation
        self._start_simulation(evaluation)

        # Reset observers and state
        self.tl_tracker.reset()
        self.state = self.empty_state
        
        return self.state, {}

    def _initialize_episode(self, begin_time: Optional[int]) -> bool:
        """Initialize episode parameters and return whether it's an evaluation episode."""
        if begin_time is not None:
            self.begin_time = begin_time
            return True
        else:
            self.begin_time = self.inflow_time
            return False

    def _prepare_traffic(self, evaluation: bool, route_file: str) -> None:
        """Prepare traffic for the episode."""
        training_enter_std = 0 if evaluation else 15
        if self.random_traffic:
            traffic_demand = random.randint(self.min_traffic_demand, self.max_traffic_demand)
            create_random_traffic(self.sumo_path, route_file, traffic_demand, self.episode_length, self.inflow_time)
        else:
            randomize_traffic(self.sumo_path, route_file, training_enter_std=training_enter_std)

    def _add_ego_vehicle(self, route_file: str) -> None:
        """Add ego vehicle to the route file."""
        add_vehicle_to_route_file(
            route_file=os.path.join(self.sumo_path, route_file),
            vehicle_id='ego',
            route=random.choice(self.ego_routes),
            depart_time=self.begin_time
        )

    def _start_simulation(self, evaluation: bool) -> None:
        """Configure and start SUMO simulation."""
        self._sumo_cmd = configure_sumo(
            sumo_path=self.sumo_path,
            net_file='net.net.xml',
            route_file='training.rou.xml' if not evaluation else 'evaluation.rou.xml',
            begin_time=self.begin_time - self.inflow_time,
            seed=self.config.getint("Simulation", "seed", fallback=42),
        )   

        while True:
            try:
                traci.start(self._sumo_cmd)
                break
            except traci.exceptions.TraCIException as e:
                logger.error(f'TraCIException encountered: {e}. Retrying...')
                self._cleanup()

    def _is_ego_vehicle_present(self) -> bool:
        """Check if ego vehicle is present in simulation."""
        return 'ego' in traci.vehicle.getIDList()

    def _process_simulation_step(self, action: float) -> bool:
        """Process one simulation step."""
        self.action_definition.set_action(action)
        self._simulation_step()
        self._update_simulation_state(action)
        return False

    def _cleanup(self) -> None:
        """Clean up SUMO simulation."""
        traci.close()

    def _simulation_step(self) -> None:
        """Advance the simulation by one step."""
        traci.simulation.step()
        self.simulation_time = traci.simulation.getTime()

    def _create_observation_space(self, depth_observation: bool=True) -> None:
        """Create observation space for the environment."""
        self.states_dict = self.observer.states
        self.state_multiplier_dict = self.observer.multiplier_dict

        if depth_observation:
            self.observation_space = Dict(
                {
                    key: Box(
                        low=-np.inf, high=np.inf, shape=self.state_multiplier_dict[key], dtype=np.float32
                    )
                    for key in self.states_dict[0]
                }
                )
        else:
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

    def _is_ego_vehicle_valid(self) -> bool:
        """Check if ego vehicle is still in simulation and approaching a traffic light."""
        return ('ego' in traci.vehicle.getIDList() and 
                traci.vehicle.getNextTLS('ego'))

    def _update_simulation_state(self, action: float) -> None:
        """Update the simulation state and collect rewards."""
        self.observer.update_tls()
        self.observer.get_state()
        self.observer.get_reward()
        self.state = self.observer.return_state()
        self.reward, self.individual_rewards = self.observer.return_reward()
        self.observer.old_action = action

    def _check_states(self) -> None:
        """Validate states against observation space."""
        for key in self.state.keys():
            if key not in self.observation_space.keys():
                raise ValueError(f"State {key} is not in the observation space")
        
        for key, space in self.observation_space.spaces.items():
            val = self.state[key]
            
            if torch.tensor(val).shape != space.shape:
                raise ValueError(
                    f"Observation '{key}' has shape {torch.tensor(val).shape}, "
                    f"expected {space.shape}."
                )

            if not space.contains(torch.tensor(val)):
                raise ValueError(
                    f"Observation '{key}' with value {torch.tensor(val)} is not in space bounds "
                    f"[{space.low}, {space.high}]."
                )
    
    def get_sumo_path(self) -> str:
        return self.sumo_path

class DecentralGlosaEnv(BaseGlosaEnv):
    """Multi-agent version of the SUMO GLOSA environment.
    
    This environment extends the base GLOSA environment to support multiple vehicles
    via parameter sharing. It manages both learning and non-learning agents in the
    simulation.

    Additional Attributes:
        min_penetration_rate (float): Minimum ratio of learning to non-learning agents
        max_penetration_rate (float): Maximum ratio of learning to non-learning agents
        vehicle_info_manager (AgentObserver): Manager for vehicle information
        agent_policy: Policy for non-learning agents
    """
    POLICY_TYPE = "decentral"
    EPISODE_TYPE = "ego_based"
    def __init__(
        self,
        config: configparser.ConfigParser,
        sumo_path: str,
        experiment_name: str,
        env_num: int = 0,
        evaluator: Optional[Callable] = None,
        benchmark_reward: Optional[DictType[str, float]] = None
    ):
        super().__init__(config, sumo_path, experiment_name, env_num, evaluator, benchmark_reward)
        self.min_penetration_rate = config.getfloat('Multi_Agent', 'min_penetration_rate')
        self.max_penetration_rate = config.getfloat('Multi_Agent', 'max_penetration_rate')

        self.agent_policy = None
        

    def step(self, action: float) -> Tuple[List[float], float, bool, DictType[str, Any]]:
        return super().step(action)
        
    def _process_simulation_step(self, action: float) -> bool:
        """Process one simulation step."""
        # Apply the action of the ego vehicle
        self.action_definition.set_action(action)
        # Apply the action of the non-learning agents
        self._execute_actions_nonlearners()
        self._simulation_step()
        self._update_simulation_state(action)
        return False
    
    def reset(self, **kwargs) -> Tuple[List[float], DictType[str, Any]]:
        # Reset base environment and agent observer in one line
        self.state, _ = super().reset(**kwargs)
        # Reset agent observer with current penetration rate
        v2x_penetration = kwargs.get('v2x_penetration')
        if v2x_penetration is None:
            self.penetration_rate = random.uniform(self.min_penetration_rate, self.max_penetration_rate)
        else:
            self.penetration_rate = v2x_penetration
        self.agent_tracker.reset(self.penetration_rate)
        return self.state, {}
    
    def _execute_actions_nonlearners(self):
        self.agent_tracker.update_agents()
        # Get states for all agents
        # Update state for each agent's observer
        for agent_id, agent_items in self.agent_tracker.agents.items():
            agent_items['observer'].get_state()
        
        # Batch predict actions
        states = []
        for agent_id, agent_items in self.agent_tracker.agents.items():
            current_state = agent_items['observer'].return_state()
            current_state['id'] = agent_id
            states.append(current_state)
        if states:  # Only predict if there are agents
            assert self.agent_policy is not None, "Agent policy is not set"
            merged_state = {feature: [] for feature in states[0].keys()}
            for vehicle_state in states:
                for feature in vehicle_state.keys():
                    merged_state[feature].append(vehicle_state[feature])
            actions, _ = self.agent_policy.predict(observation=merged_state, deterministic=True)
            
            # Apply actions to each agent
            for agent_id, action in zip(self.agent_tracker.agents.keys(), actions):
                self.action_definition.set_action(action, agent_id)
                self.agent_tracker.agents[agent_id]['observer'].current_action = action

    def load_policy(self, policy_path: str):
        self.agent_policy = PPO.load(policy_path)

class CentralGLOSAEnv(DecentralGlosaEnv):
    """
    This class inherits the SumoGlosaEnv class and adapts it to a traffic light centric enviornment.
    I.e. no ego vehicle is inserted into the simulation, but rather the GLOSA vehicles depend purely on the prenetraiton rate
    defined in the config file.
    During training, this environment can be used to train a centric agent, which controlls all vehicles approaching the traffic light and not
    decentraliced each agent.
    """
    POLICY_TYPE = "central"
    EPISODE_TYPE = "time_based"
    def __init__(self, config: configparser.ConfigParser, sumo_path: str, experiment_name: str, env_num: int = 0, evaluator: Optional[Callable] = None, benchmark_reward: Optional[DictType[str, float]] = None):
        super().__init__(config, sumo_path, experiment_name, env_num, evaluator, benchmark_reward)
        self.observer = CentralizedVehicleObserver(config, self.tl_tracker, self.agent_tracker)
        self._create_observation_space(depth_observation=False)
        self.empty_state = zeros_observation(self.observation_space)
        self._save_env_information()
        self.action_space = Box(low=-1, high=1, shape=(50,))
        self.episode_length = self.config.getint('Simulation', 'episode_length')
    
    def step(self, action: float) -> Tuple[List[float], float, bool, DictType[str, Any]]:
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
        
        self.current_id_mapping = self.state['id_mapping'] # keep track of the id mapping to properly set the actions in the next step
        for key in self.state:
            if key == "id":
                continue
            if np.array(self.state[key]).shape != self.observation_space.spaces[key].shape:
                raise ValueError(f"State {key} has shape {np.array(self.state[key]).shape}, expected {self.observation_space.spaces[key].shape}")
        return self.state, self.reward, done, truncation, info   

    
    def _process_simulation_step(self, actions: np.ndarray) -> bool:
        """Process one simulation step."""
        # Get the relevant actions out of the actions and the id mapping
        if len(actions.shape) == 2:
            actions = actions.squeeze(0)
        if hasattr(self, 'current_id_mapping'):
            actions = actions * self.current_id_mapping
            filtered_actions = actions[actions != 0]
            for vehicle_id, action in zip(self.agent_tracker.agents.keys(), filtered_actions):
                self.action_definition.set_action(action, vehicle_id)
        self._simulation_step()
        self._update_simulation_state()
        return False

    def _update_simulation_state(self) -> None:
        """Update the simulation state and collect rewards."""
        self.agent_tracker.update_agents()
        self.observer.get_state()
        self.observer.get_reward()
        self.state = self.observer.return_state()

        # add the id to the state, mainly used for the behavior cloning from model based policy
        self.state['id'] = [agent_id for agent_id in self.agent_tracker.agents.keys()]

        self.reward, self.individual_rewards = self.observer.return_reward()

    def reset(self, **kwargs) -> Tuple[List[float], DictType[str, Any]]:
        kwargs['add_ego_vehicle'] = False
        self.state, info = super().reset(**kwargs)
        self.state['id'] = [agent_id for agent_id in self.agent_tracker.agents.keys()]
        if hasattr(self, 'current_id_mapping'):
            del self.current_id_mapping # delete the id mapping to avoid setting action from old episode
        return self.state, {}

class DummyCentralGLOSAEnv(CentralGLOSAEnv):
    """
    This class creates a variant of the CentralGLOSAEnv, where the environment itself is run in centralized mode but the
    the vehicles approaching the traffic light are controlled by the decentralized policy.
    """
    POLICY_TYPE = "decentral"
    EPISODE_TYPE = "time_based"
    def __init__(self, config: configparser.ConfigParser, sumo_path: str, experiment_name: str, env_num: int = 0, evaluator: Optional[Callable] = None, benchmark_reward: Optional[DictType[str, float]] = None):
        super().__init__(config, sumo_path, experiment_name, env_num, evaluator, benchmark_reward)
    
    def step(self, action: float) -> Tuple[List[float], float, bool, DictType[str, Any]]:
        truncation = False
        done = False
        info = {}
        while True:
            # Wait for the inflow time to pass
            if traci.simulation.getTime() >= self.begin_time:
                break
            self._simulation_step()
        
        self._execute_actions_nonlearners()
        self._simulation_step()
        self._update_simulation_step()
        
        # update the evaluator if present
        if self.evaluator:
            self.evaluator.update(self.reward, current_agents=list(self.agent_tracker.agents.keys()))

        if self.simulation_time >= self.begin_time + self.episode_length:
            done = True
            self._cleanup()

        return self.observation_space.sample(), self.reward, done, truncation, info
    
    def _update_simulation_step(self):
        self.observer.get_state()
        self.observer.get_reward()
        self.state = self.observer.return_state()

    def _execute_actions_nonlearners(self):
        self.agent_tracker.update_agents()
        # Get states for all agents
        # Update state for each agent's observer
        for agent_id, agent_items in self.agent_tracker.agents.items():
            agent_items['observer'].get_state()
        
        # Batch predict actions
        states = []
        for agent_id, agent_items in self.agent_tracker.agents.items():
            current_state = agent_items['observer'].return_state()
            current_state['id'] = agent_id
            states.append(current_state)
        if states:  # Only predict if there are agents
            assert self.agent_policy is not None, "Agent policy is not set"
            merged_state = {feature: [] for feature in states[0].keys()}
            for vehicle_state in states:
                for feature in vehicle_state.keys():
                    merged_state[feature].append(vehicle_state[feature])
            actions, _ = self.agent_policy.predict(observation=merged_state, deterministic=True)
            
            # Apply actions to each agent
            for agent_id, action in zip(self.agent_tracker.agents.keys(), actions):
                self.action_definition.set_action(action, agent_id)
                self.agent_tracker.agents[agent_id]['observer'].current_action = action

class ImSUMOEnv(CentralGLOSAEnv):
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
    
    def step(self, action: DictType[str, Any]) -> Tuple[List[float], float, bool, DictType[str, Any]]:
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

if __name__ == "__main__":
    print("Can not execute as main module")
    exit()
else:
    log = logging.getLogger("__main__." + __name__)


            
