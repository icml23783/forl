import configparser
import logging
import os
import random
import shutil
import torch
from typing import Dict as DictType,  Optional
from types import SimpleNamespace

import libsumo as traci
import numpy as np
from gymnasium import Env
from gymnasium.spaces import Box, Dict, Discrete
import gymnasium as gym

import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from SUMO_gym.state import JunctionManager
from utilss.evaluation import Evaluator
from utilss.utils_ import configure_sumo, zeros_observation, prepare_traffic, create_random_traffic, read_config_file, create_experiment_name
from utilss.tl import get_tl_infos
from utilss.prediction import TlsPredictionInterpreter

import sys
from glosa_rl.agents.glosa_agent_factory import AgentFactory
from glosa_rl.GLOSA_gym.action import ActionDefinition
from glosa_rl.GLOSA_gym.simulation_tracker import TlTracker

from forecasting_rl.sap.inference import SAPRunner


# Configure module-level logger
log = logging.getLogger("experiment_logger")


class SumoTlEnv(Env):
    """
    A base SUMO environment that sets up the simulation and provides common utilities.
    """

    def __init__(
        self,
        config: configparser.ConfigParser,
        traffic_light: dict,
        sumo_path: str,
        env_num: int,
        benchmark_reward: Optional[DictType[str, float]] = None,
        evaluator: Optional[Evaluator] = None,
        flatten_observations: bool = False,
        **kwargs
    ) -> None:
        """
        Initialize the SUMO environment.

        Args:
            config: Configuration parser with simulation settings.
            traffic_light: the traffic light id that is controlled
            sumo_path: Path to the SUMO model.
            env_num: Environment number (used for seeding).
            benchmark_reward: Benchmark rewards for scaling.
            evaluator: An evaluator object to monitor simulation performance.
        """
        super().__init__()
        self.env_num = env_num
        self.config = config
        self.sumo_path = sumo_path
        self.benchmark_reward = benchmark_reward

        # FCO parameters
        self.min_v2x_penetration = config.getfloat("FCO", "min_v2x_penetration")
        self.max_v2x_penetration = config.getfloat("FCO", "max_v2x_penetration")

        # SUMO simulation parameters
        self.random_traffic = config.getboolean("simulation", "random_traffic")
        self.min_traffic_demand = config.getint("simulation", "min_traffic_demand", fallback=None)
        self.max_traffic_demand = config.getint("simulation", "max_traffic_demand", fallback=None)
        self.min_start_time = config.getint("simulation", "min_start_time", fallback=None)
        self.max_start_time = config.getint("simulation", "max_start_time", fallback=None)
        self.inflow_time = config.getint("simulation", "inflow_time")
        self.episode_length = config.getint("simulation", "episode_length")


        self.seed = config.getint("RL-Training", "seed") + env_num
        self.total_timesteps = 0
        random.seed(self.seed)
        np.random.seed(self.seed)
        self.evaluator = evaluator
        self.traffic_light_id = list(traffic_light.keys())[0]
        self.reward_weights = {
            option: float(config.get("RL-Reward", option))
            for option in config.options("RL-Reward")
            if not option.endswith("_")
        }

        self.junction_manager = JunctionManager(
            traffic_light, config
        )
        self._create_observation_space(target=self)
        if flatten_observations:
            self.flatten_observation = flatten_observations
            self.observation_space = self._flatten_observations(self.observation_space)
        else:
            self.flatten_observation = False
        self.empty_state = zeros_observation(self.observation_space)

        if kwargs.get("bc_target_config", None) is not None:
            self.bc_target_config = kwargs.get("bc_target_config")
            self.bc = SimpleNamespace()
            self.bc.junction_manager = JunctionManager(
                traffic_light, self.bc_target_config
            )
            self._create_observation_space(target=self.bc)
            self.bc.empty_state = zeros_observation(self.bc.observation_space)
    

    def step(self, actions):
        """
        Execute one time step within the environment.
        This method should be overridden by subclasses.
        """
        raise NotImplementedError

    def reset(self, **kwargs) -> tuple:
        """
        Reset the environment for a new episode.

        Keyword Args:
            start_time: (Optional) Explicit start time for evaluation.
            v2x_penetration: (Optional) Explicit v2x penetration rate for evaluation.

        Returns:
            A tuple containing the initial state and an empty info dict.
        """
        # Get the start time and v2x penetration for the next episode
        begin_time = kwargs.get("start_time", None)
        traffic_demand = kwargs.get("traffic_demand", None)
        v2x_penetration = kwargs.get("v2x_penetration", None)
        self.traffic_demand = traffic_demand
        self.begin_time = begin_time
        self.v2x_penetration = v2x_penetration

        evaluation = self._initialize_episode(begin_time, v2x_penetration, traffic_demand)

        self.end_time = self.begin_time + self.episode_length

        if evaluation:
            if self.random_traffic:
                route_file = f"evaluation_{traffic_demand}.rou.xml"
            else:
                route_file = "evaluation.rou.xml"
        else:
            route_file = "training.rou.xml"
            self._prepare_traffic(evaluation, route_file)

        self._start_simulation(route_file)

        log.debug(
            f"Restarting environment {self.env_num} with start time {self.begin_time}, "
            f"v2x penetration rate {self.v2x_penetration}"
            + (f", traffic demand {self.traffic_demand}" if self.traffic_demand is not None else "")
        )

        # Reset the observation state
        state = zeros_observation(self.observation_space)
        self.last_obs = state

        # Reset the junction manager
        self.junction_manager.reset(v2x_penetration=self.v2x_penetration)

        if hasattr(self, "bc_target_config"):
            self.bc.junction_manager.reset(v2x_penetration=self.v2x_penetration)
            self.bc.state = zeros_observation(self.bc.observation_space)
        info = {}

        return state, info

    def _initialize_episode(self, begin_time: Optional[int], v2x_penetration: Optional[float], traffic_demand: Optional[int]) -> bool:
        """Initialize episode parameters and return whether it's an evaluation episode."""
        # Handle random traffic case
        if self.random_traffic:
            if traffic_demand is not None:
                # Use provided traffic demand and validate v2x penetration
                self.traffic_demand = traffic_demand
                assert v2x_penetration is not None, "v2x_penetration must be provided if random_traffic is True"
                self.v2x_penetration = v2x_penetration
                self.begin_time = self.inflow_time
                return True
            else:
                # Generate random traffic demand if not provided
                self.traffic_demand = random.randint(self.min_traffic_demand, self.max_traffic_demand)
                self.v2x_penetration = random.uniform(self.min_v2x_penetration, self.max_v2x_penetration)
                self.begin_time = self.inflow_time
                return False

        # Handle explicit start time case
        if begin_time is not None:
            self.begin_time = begin_time
            assert v2x_penetration is not None, "v2x_penetration must be provided if begin_time is provided"
            self.v2x_penetration = v2x_penetration
            return True
            
        # Default case - generate random parameters
        self.begin_time = random.randint(self.min_start_time, self.max_start_time)
        self.v2x_penetration = random.uniform(self.min_v2x_penetration, self.max_v2x_penetration)
        return False

    def _prepare_traffic(self, evaluation: bool, route_file: str) -> None:
        """Prepare traffic for the episode."""
        training_enter_std = 0 if evaluation else 15
        if self.random_traffic:
            traffic_demand = random.randint(self.min_traffic_demand, self.max_traffic_demand)
            create_random_traffic(self.sumo_path, route_file, traffic_demand, self.episode_length, self.inflow_time)
        else:
            prepare_traffic(self.sumo_path, route_file, training_enter_std=training_enter_std)
    
    def _start_simulation(self, route_file: str) -> None:
        """Configure and start SUMO simulation."""
        self._sumo_cmd = configure_sumo(
            sumo_path=self.sumo_path,
            net_file='net.net.xml',
            route_file=route_file,
            begin_time=self.begin_time - self.inflow_time,
            seed=self.config.getint("Simulation", "seed", fallback=42),
        )

        while True:
            try:
                traci.start(self._sumo_cmd)
                break
            except traci.exceptions.TraCIException as e:
                log.error(f'TraCIException encountered: {e}. Retrying...')
                traci.close()
        
    def close(self) -> None:
        """
        Clean up the simulation.
        """
        if traci.isLoaded():
            traci.close()
            print(f"Closed environment {self.env_num}")
        super().close()

    def _create_observation_space(self, target) -> None:
        """
        Create a flattened observation space for compatibility with feature extractors.

        This method constructs the observation space based on the states and multipliers
        provided by the junction manager and saves the configuration to a file.
        """
        # Retrieve state information from the junction manager observer
        target.num_states = 0
        target.states_dict = target.junction_manager.junction_observers[self.traffic_light_id].states
        target.state_multiplier_dict = (
            target.junction_manager.junction_observers[self.traffic_light_id].multiplier_dict
        )

        target.observation_space = Dict(
            {
                key: Box(
                    low=0, high=np.inf, shape=target.state_multiplier_dict[key], dtype=np.float32
                )
                for key in target.states_dict
            }
        )

        # Combine state information for use by feature extractors
        env_information = {
            "states_dict": target.states_dict,
            "multiplier_dict": target.state_multiplier_dict,
        }
        env_information_path = os.path.join(os.path.dirname(self.sumo_path), "env_information.npy")
        if not os.path.exists(env_information_path):
            np.save(env_information_path, env_information)

    def _check_episode_done(self) -> bool:
        """
        Check if the current simulation time exceeds the episode end time.

        Returns:
            True if the simulation should be terminated, False otherwise.
        """
        return traci.simulation.getTime() >= self.end_time

    def _simulate(self, steps: int) -> bool:
        """
        Run the simulation for a given number of steps.

        Args:
            steps: The number of simulation steps to execute.

        Returns:
            True if the episode ends during simulation, False otherwise.
        """
        self.co2_emissions = []
        self.waiting_time = []
        self.travel_time = []
        for _ in range(steps):
            try:
                traci.simulationStep()
            except Exception as e:
                log.error(f"Error simulating the environment: {e} with begin time {self.begin_time}")
            self.junction_manager.get_rewards()

            if self.evaluator is not None:
                self.evaluator.update()  # Update evaluation metrics
            self.co2_emissions.append(sum([traci.vehicle.getCO2Emission(vehicle) for vehicle in traci.vehicle.getIDList()]) / 1e6)
            self.waiting_time.append(sum([1 if traci.vehicle.getSpeed(vehicle) < 0.1 else 0 for vehicle in traci.vehicle.getIDList()]))
            self.travel_time.append(sum([1 for vehicle in traci.vehicle.getIDList()]))
            if self._check_episode_done():
                return True
        return False

    def _flatten_observations(self, observation: Dict) -> Dict:
        """
        Some implementations do not natively support an dict observation space.
        We therefore offer the option to flatten the observation space to a single box observation.
        this function should automatically work for the observation space and observation alignment
        """
        if isinstance(observation[list(observation.keys())[0]], Box): # observation space case
            total_dim = sum([v.shape[0] for v in observation.values()])
            return Box(low=0, high=np.inf, shape=(total_dim,), dtype=np.float32)
        else: # observation case
            merged_observation = np.concatenate([v for v in observation.values()], axis=0)
            return merged_observation

class SumoPhaseTlEnv(SumoTlEnv):
    """
    A SUMO environment that handles traffic light phase changes with separate yellow and red phases.
    """

    def __init__(
        self,
        config: configparser.ConfigParser,
        traffic_light: dict,
        sumo_path: str,
        env_num: int,
        benchmark_reward: Optional[float] = None,
        evaluator: Optional[Evaluator] = None,
        **kwargs
    ) -> None:
        """
        Initialize the phase-based SUMO environment.

        Args:
            config: Configuration parser with simulation settings.
            traffic_light: the traffic light id and information about the phases and indexes
            sumo_path: Path to the SUMO model.
            env_num: Environment number (used for seeding).
            benchmark_reward: Benchmark rewards for scaling.
            evaluator: An evaluator object to monitor simulation performance.
        """
        super().__init__(config, traffic_light, sumo_path, env_num, benchmark_reward, evaluator, **kwargs)

        self.action_space = Discrete(
            4, seed=self.config.getint("RL-Training", "seed") + env_num
        )

        self.green_duration = config.getint("simulation", "green_duration")
        self.yellow_duration = config.getint("simulation", "yellow_duration")
        self.red_duration = config.getint("simulation", "red_duration")
        self.skip_yellow_red = config.getboolean("simulation", "skip_yellow_red")
        self.previous_action = 0

    def step(self, action) -> tuple:
        """
        Execute a simulation step using the given action and optional predicted actions.

        Args:
            action: The chosen action.

        Returns:
            A tuple of (state_sequence, single_reward, done, truncation, info).
        """
        action_value = int(action.item()) if isinstance(action, (torch.Tensor, np.ndarray)) else int(action)
        num_vehicles = len(self.junction_manager.junction_observers[self.traffic_light_id].vehicle_count_tracker.vehicles)
        
        info = {
            "action": action_value,
            "begin_time": self.begin_time,
            "v2x_penetration": self.v2x_penetration,
            "num_vehicles": num_vehicles
        }
        truncation = False  # Currently unused
        done = False
        self.junction_manager.set_action(action_value)
        if hasattr(self, "bc_target_config"):
            self.bc.junction_manager.set_action(action_value)

        # If the action has changed, run yellow and red phases before green
        if self.previous_action != action_value and not self.skip_yellow_red:
            self._set_yellow_phase(self.previous_action, self.traffic_light_id)
            done = self._simulate(self.yellow_duration)
            if not done:
                self._set_red_phase(self.previous_action, self.traffic_light_id)
                done = self._simulate(self.red_duration)

        if not done:
            self._set_green_phase(action_value, self.traffic_light_id)
            done = self._simulate(self.green_duration)

        self.previous_action = action_value

        # Retrieve the current state and reward information
        self.junction_manager.get_states()
        state = self.junction_manager.return_states()
        if hasattr(self, "bc_target_config"):
            self.bc.junction_manager.get_states()
            self.bc.state = self.bc.junction_manager.return_states()[self.traffic_light_id]
        self.reward, individual_rewards = self.junction_manager.return_rewards()
        info["individual_rewards"] = individual_rewards[self.traffic_light_id]

        # Extract state sequence and reward for the current traffic light
        state_dict = state[self.traffic_light_id]
        scaled_reward = self.reward[self.traffic_light_id]

        # Scale reward if benchmark_reward is provided
        if self.benchmark_reward is not None:
            ind_rewards = individual_rewards[self.traffic_light_id]
            # Scale individual rewards using benchmark values and weight factors
            scaled_rewards = {
                k: -(v / (b + 1e-6))
                for k, v, b in zip(ind_rewards.keys(), ind_rewards.values(), self.benchmark_reward.values())
            }
            scaled_reward = np.sum([v * self.reward_weights[k] for k, v in scaled_rewards.items()])
            info["individual_rewards"] = scaled_rewards

        self.total_timesteps += 1

        if self.flatten_observation:
            state = self._flatten_observations(state_dict)
        else:
            state = state_dict
        if hasattr(self, 'co2_emissions'):
            info['co2_emissions'] = np.sum(self.co2_emissions).item()
            info['waiting_time'] = np.sum(self.waiting_time).item()
            info['travel_time'] = np.sum(self.travel_time).item()
        # print(f'waiting_time: {info["waiting_time"]}; scaled_reward: {scaled_reward}')
        return state, scaled_reward, done, truncation, info

    def reset(self, **kwargs) -> tuple:
        """
        Reset the environment and initialize the previous action.

        Returns:
            The initial state and an empty info dictionary.
        """
        self.previous_action = 0
        return super().reset(**kwargs)

    @staticmethod
    def _set_green_phase(action: int, light_id: str) -> None:
        """
        Set the green phase for the specified traffic light.

        Args:
            action: The action code determining the green phase.
            light_id: The identifier of the traffic light.
        """
        green_phase_code = int(action) #  * 3
        traci.trafficlight.setPhase(light_id, green_phase_code)

    @staticmethod
    def _set_yellow_phase(action: int, light_id: str) -> None:
        """
        Set the yellow phase for the specified traffic light.

        Args:
            action: The previous action code used to determine the yellow phase.
            light_id: The identifier of the traffic light.
        """
        yellow_phase_code = int(action) * 3 + 1
        traci.trafficlight.setPhase(light_id, yellow_phase_code)

    @staticmethod
    def _set_red_phase(action: int, light_id: str) -> None:
        """
        Set the red phase for the specified traffic light.

        Args:
            action: The previous action code used to determine the red phase.
            light_id: The identifier of the traffic light.
        """
        red_phase_code = action * 3 + 2 
        traci.trafficlight.setPhase(light_id, red_phase_code)

class VehiclesBehaveAsGlosaWrapper(gym.Wrapper):
    """
    This wrapper is used to make the vehicles behave as GLOSA vehicles.
    during the step function of the sumo simulation. 

    This requires that the TL env is already wrapped around the forwarding model. Alternatively the sap approch can be used to get the future actions.
    """
    def __init__(
        self,
        env,
        glosa_type: str = "classic",
        glosa_path: str = None,
        forecasting_type: str = "deterministic",
        sap_path: str = None,
        record_traci_metrics: bool = True
    ):
        """
        Args:
            env: the environment to wrap
            glosa_type: the type of GLOSA agent to use
            glosa_path: the path to the GLOSA agent if it a learning based agent
            forecasting_type: the type of forecasting to use (deterministic, deterministic_sap, deterministic_interpreted, probabilities, feature_hooking)
            sap_path: the path to the SAP appraoch in exforl to the get the actions
            record_traci_metrics: whether to record the traci metrics
        """
        super().__init__(env)
        self.base_env = env.unwrapped # the unwrapped tls env
        self.prediction_env = env # the env wrapped in the prediction wrapper
        self.forecasting_output = forecasting_type
        assert isinstance(self.base_env, SumoPhaseTlEnv), "VehiclesBehaveAsGlosaWrapper can only be used with SumoPhaseTlEnv"

        # initialize the classic GLOSA Agent
        self.glosa_agent = AgentFactory(glosa_type).create() # currently we only support the classic GLOSA agent in this setting

        # load the config for the GLOSA agent
        config_path = "glosa_rl/configs/glosa_config.ini"
        glosa_config = read_config_file(config_path)
        
        # create an action definition instance
        self.action_definition = ActionDefinition(glosa_config)

        # load the SAP predictor if it is used as forecasting type
        if self.forecasting_output == "deterministic_sap":
            self.sap_runner = SAPRunner(sap_path, device='cuda' if torch.cuda.is_available() else 'cpu')

        # initialize the tls prediction interpreter
        # it converts the actions of the TLS agent into phases of the TLS.
        # Those phases can then be unsed by the GLOSA agents
        self.tls_prediction_interpreter = TlsPredictionInterpreter(
            config=self.base_env.config,
            net_file=self.base_env.config.get('simulation', 'net_file'), 
            intersection="J2",
            forecasting_output=self.forecasting_output
        )

        # create the traffic light tracker which is used by the GLOSA agent to
        # to gather the upcoming traffic light phases
        self.tl_tracker = TlTracker()
        self.tl_tracker.rl_tls = True # tells the tls tracker that the tls is controlled by an rl agent
        self.tl_tracker.tls_rl_interpreter = self.tls_prediction_interpreter
        if hasattr(self.glosa_agent, 'set_tl_tracker'): # the normal GLOSa does not have this method
            self.glosa_agent.set_tl_tracker(self.tl_tracker)

        # overwrite the _simulate function of the environment with the one that is used by the GLOSA agent
        self.base_env._simulate = self._simulate

        # record metrics
        self.record_traci_metrics = record_traci_metrics
    
    def reset(self, **kwargs) -> tuple:
        # reset the tl tracker
        self.tl_tracker.reset()
        return self.prediction_env.reset(**kwargs)

    def step(self, action) -> tuple:
        """
        We first save the action in self and then call the step function of the environment.
        """
        if isinstance(action, np.int64):
            forecasted_actions = self.get_exforl_predictions(action) # utelize the SAP appraoch in exforl to the get the actions # TODO reintegrate this
        else:
            forecasted_actions = action
        self.tls_prediction_interpreter.set_actions(forecasted_actions)
        obs, reward, done, truncation, info = self.prediction_env.step(action)
        info['co2_emissions'] = np.sum(self.co2_emissions).item()
        info['waiting_time'] = np.sum(self.waiting_time).item()
        info['travel_time'] = np.sum(self.travel_time).item()
        return obs, reward, done, truncation, info
    
    def get_exforl_predictions(self, action):
        predictor = self.prediction_env.predictor
        obs_tensor = torch.as_tensor(self.prediction_env._last_obs, dtype=torch.float32).to("cpu").unsqueeze(0)
        act_tensor = torch.as_tensor(action, dtype=torch.long).to("cpu").unsqueeze(0)
        preds_t = predictor(obs_tensor, act_tensor).squeeze(0)  # (H, A)
        preds_indices = preds_t.argmax(dim=-1).cpu().numpy()
        if preds_indices.ndim > 1 and preds_indices.shape[0] == 1:
            preds_indices = preds_indices[0]
        all_predictions = np.concatenate([np.array([action]), preds_indices])
        return all_predictions
    
    def _simulate(self, steps: int) -> bool:
        """
        Run the simulation for a given number of steps.
        We adapt the normal _simulate function from the environment and run set the speed/acceleration recommondation 
        for teh GLOSA agent in every step.

        Args:
            steps: The number of simulation steps to execute.

        Returns:
            True if the episode ends during simulation, False otherwise.
        """
        self.co2_emissions = []
        self.waiting_time = []
        self.travel_time = []
        for _ in range(steps):
            # updat ethe tl_tracker
            self.tl_tracker._get_upcoming_phases()
            # before stepping the environment, we set the speed/acceleration recommondation for the GLOSA agent
            # first build the observation for the GLOSA agent
            obs = {'id': list(traci.vehicle.getIDList())}
            if len(obs['id']) > 0:
                glosa_results, _ = self.glosa_agent.predict(obs)
                for vehicle, action in zip(obs['id'], glosa_results):
                    self.action_definition.set_action(action=action, vehicle_id=vehicle)
                    #print(action)

            # once we applied the glosa actions, we can step the environment
            try:
                traci.simulationStep()
            except Exception as e:
                log.error(f"Error simulating the environment: {e} with begin time {self.begin_time}")
            self.base_env.junction_manager.get_rewards()

            if self.base_env.evaluator is not None:
                self.base_env.evaluator.update()  # Update evaluation metrics
            self.co2_emissions.append(sum([traci.vehicle.getCO2Emission(vehicle) for vehicle in traci.vehicle.getIDList()]) / 1e6)
            self.waiting_time.append(sum([1 if traci.vehicle.getSpeed(vehicle) < 0.1 else 0 for vehicle in traci.vehicle.getIDList()]))
            self.travel_time.append(sum([1 for vehicle in traci.vehicle.getIDList()]))
            if self.base_env._check_episode_done():
                return True
        return False

        

class ParallelSumoPhaseTlEnv(SumoPhaseTlEnv):
    """
    This class is used to run in parallel to run a trained rl agent which was trained on the SumoPhaseTlEnv and now is run in
    inference in parallel to another agent (i.e. GLOSA). This env should behave similarly than the normal SumoPhaseTlEnv but does not start
    SUMO simulation episodes itself. Rather the simulation from the parallel env is used.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.v2x_penetration = 1 # for now we only consider full v2x penetration i.e. full observation
    
    def set_action(self, action):
        self.junction_manager.set_action(action)
        self._set_green_phase(action, self.traffic_light_id)

    def get_state(self):
        self.junction_manager.get_states()
        state = self.junction_manager.return_states()
        return state 
    
    def reset(self, **kwargs):
        # Reset the observation state
        state = zeros_observation(self.observation_space)
        self.last_obs = state

        # Reset the junction manager
        self.junction_manager.reset(v2x_penetration=self.v2x_penetration)

        return state, {}
