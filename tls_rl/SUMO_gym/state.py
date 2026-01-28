"""
File for creating the state representation and reward definition.
"""

import configparser
import os
import sys
from collections import OrderedDict
from typing import Any, Dict, List, Tuple

import libsumo as traci
import numpy as np

# Import the detection module
original_path = sys.path.copy()
detector_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "SUMO_detector_plus")
sys.path.append(detector_path)
from SUMO_gym.v2x import V2XTracker, VehicleTLTracker, VehicleWaitingTracker
import ast
sys.path = original_path


class JunctionManager:
    """
    Manages multiple junction observers for a set of traffic lights.
    """
    def __init__(
        self,
        traffic_light_dict: Dict[str, Dict[str, int]],
        config: configparser.ConfigParser,
        num_actions: int = 1,
    ) -> None:
        """
        Initialize junction observers for each traffic light.

        Args:
            traffic_light_dict: A dictionary with traffic light ids as keys and properties (phases, indexes) as values.
            config: Configuration parser with simulation and observation settings.
            num_actions: Number of available actions.
        """
        self.junction_observers: Dict[str, JunctionObserver] = {
            junction_name: JunctionObserver(
                config=config,
                junction_name=junction_name,
                num_phases=traffic_light_dict[junction_name]["phases"],
                num_indexes=traffic_light_dict[junction_name]["indexes"],
                num_actions=num_actions,
            )
            for junction_name in traffic_light_dict
        }

    def set_action(self, action: List[int]) -> None:
        """
        Set the current action for all junction observers.

        Args:
            action: List of actions to assign.
        """
        for observer in self.junction_observers.values():
            observer.current_action = action

    def get_states(self) -> None:
        """
        Update the state for each junction observer.
        """
        for observer in self.junction_observers.values():
            observer.get_state()

    def get_rewards(self) -> None:
        """
        Update the reward for each junction observer.
        """
        for observer in self.junction_observers.values():
            observer.get_reward()

    def return_states(self) -> Dict[str, Any]:
        """
        Return the current states for all junctions.

        Returns:
            A dictionary mapping junction names to their state representations.
        """
        return {name: observer.return_state() for name, observer in self.junction_observers.items()}

    def return_rewards(self) -> Tuple[Dict[str, float], Dict[str, float]]:
        """
        Return the accumulated rewards for all junctions and then reset them.

        Returns:
            A tuple containing:
                - A dictionary mapping junction names to the total reward.
                - A dictionary mapping junction names to individual reward components.
        """
        results = {name: observer.return_reward() for name, observer in self.junction_observers.items()}
        rewards = {name: res[0] for name, res in results.items()}
        individual_rewards = {name: res[1] for name, res in results.items()}
        # print(individual_rewards['J2']['waiting_reward'])
        return rewards, individual_rewards

    def reset(self, v2x_penetration: float) -> None:
        """
        Reset states, rewards, and V2X trackers for all junctions.

        Args:
            v2x_penetration: The V2X penetration rate to reset trackers.
        """
        for observer in self.junction_observers.values():
            observer.reset_state()
            observer.reset_reward()
            observer.v2x_tracker.reset(penetration_rate=v2x_penetration)
            observer.vehicle_count_tracker.reset()
            observer.vehicle_waiting_tracker.reset()


class JunctionObserver:
    """
    Observes and processes the state and reward for a single junction.
    """

    def __init__(
        self,
        config: configparser.ConfigParser,
        junction_name: str,
        num_phases: int,
        num_indexes: int,
        num_actions: int = 1,
    ) -> None:
        """
        Initialize the junction observer.

        Args:
            config: Configuration parser with observation and reward settings.
            junction_name: Identifier for the junction.
            num_phases: Number of traffic light phases.
            num_indexes: Number of indexes (e.g., lanes) at the junction.
            num_actions: Number of available actions.
        """
        self.config = config
        self.junction_name = junction_name
        self.num_phases = num_phases
        self.num_indexes = num_indexes
        self.current_action: Any = 0

        # Initialize reward settings
        reward_keys = [key for key in self.config["RL-Reward"] if not key.endswith("_")]
        reward_weights = [
            self.config.getfloat("RL-Reward", key) for key in self.config["RL-Reward"] if not key.endswith("_")
        ]
        assert any(reward_weights), "At least one reward option must be active"
        assert sum(reward_weights) == 1, "The sum of the reward weights must be 1"
        self.rewards: Dict[str, List[float]] = {key: [] for key in reward_keys}

        # Initialize the V2X tracker and features enabled by v2x
        self.v2x_tracker = V2XTracker()
        self.v2x_tracker.set_penetration_rate(1.0)
        self.v2x_features = ast.literal_eval(config.get("RL-Observation", "v2x_features"))

        # Initialiez the VehicleCountTracker
        self.vehicle_count_tracker = VehicleTLTracker()

        # Initialize the vehicle waiting tracker
        self.vehicle_waiting_tracker = VehicleWaitingTracker()

        # Initialize the detector if enabled
        if self.config.getboolean("FCO", "use_fco"):
            self.detection_method = self.config.get("FCO", "detection_method")
            self.detector = detector_factory(self.detection_method)  # TODO: add building polygons to the detector

        # Reward parameter(s)
        self.deceleration_threshold = self.config.getfloat("RL-Reward", "deceleration_threshold_")
        self.waiting_factor = self.config.getfloat("RL-Reward", "waiting_time_factor_")

        # Initialize raw traffic observation parameters if defined
        raw_traffic_options = [opt for opt in self.config._sections["RL-Observation"] if opt.startswith("raw_traffic_")]
        if any(raw_traffic_options):
            self.raw_traffic_features = 0
            self.raw_traffic_max_vehicles = self.config.getint("RL-Observation", "raw_traffic_max_vehicles")
            self.raw_traffic_max_distance = self.config.getfloat("RL-Observation", "raw_traffic_max_distance")
            self.raw_traffic_speed = self.config.getboolean("RL-Observation", "raw_traffic_speed")
            if self.raw_traffic_speed:
                self.raw_traffic_features += 1
            self.raw_traffic_distance = self.config.getboolean("RL-Observation", "raw_traffic_distance")
            if self.raw_traffic_distance:
                self.raw_traffic_features += 1
            self.raw_traffic_tls_index = self.config.getboolean("RL-Observation", "raw_traffic_tls_index")
            if self.raw_traffic_tls_index:
                self.raw_traffic_features += self.num_indexes
            self.raw_traffic_position = self.config.getboolean("RL-Observation", "raw_traffic_position")
            if self.raw_traffic_position:
                self.raw_traffic_features += 2

        self.states: OrderedDict = OrderedDict()
        self.multiplier_dict: Dict[str, Any] = {}
        self._set_active_states()

    def get_state(self) -> None:
        """
        Retrieve and update the state representation for the current timestep.
        The method processes various features such as traffic volume, DTSE, current action,
        and raw traffic information.
        """
        # Update V2X tracker if penetration rate is below 1.0
        if hasattr(self, "v2x_tracker") and self.v2x_tracker.penetration_rate < 1.0:
            self.v2x_tracker.update()
            v2x_vehicles = self.v2x_tracker.v2x_vehicles
            if hasattr(self, "detector"):
                # Add extra detections based on FCO if available
                v2x_vehicles = self._add_fco_detections(v2x_vehicles)
        else:
            v2x_vehicles = traci.vehicle.getIDList()
        
        # Get all vehicles in the simulation
        all_vehicles = traci.vehicle.getIDList()

        # Create dict with the vehicles that approach the relevant intersection and their index
        intersection_vehicles = {}
        for vehicle in all_vehicles:
            info = traci.vehicle.getNextTLS(vehicle)
            if info and info[0][0] == self.junction_name:
                intersection_vehicles[vehicle] = {'index': info[0][1], 'distance': info[0][2]}
        self.vehicle_count_tracker.update(list(intersection_vehicles.keys()))

        for state_feature in self.states:
            # Determine the available vehicles based on the feature
            if state_feature in self.v2x_features:
                available_vehicles = v2x_vehicles
            else:
                available_vehicles = all_vehicles
            
            # Update the state based on the feature
            if state_feature == "volume_tl_index":
                # Count the number of vehicles for each traffic light index
                index_counter = {i: 0 for i in range(self.num_indexes)}
                for vehicle in available_vehicles:
                    if vehicle in intersection_vehicles:
                        tls_index = intersection_vehicles[vehicle]['index']
                        index_counter[tls_index] += 1
                self.states[state_feature] = list(index_counter.values())

            if state_feature == "queue_tl_index":
                # Count the number of vehicles for each traffic light index in the queue
                index_counter = {i: 0 for i in range(self.num_indexes)}
                for vehicle in available_vehicles:
                    if traci.vehicle.getSpeed(vehicle) < 0.1:
                        if vehicle in intersection_vehicles:
                            tls_index = intersection_vehicles[vehicle]['index']
                            index_counter[tls_index] += 1   
                self.states[state_feature] = list(index_counter.values())
            
            if state_feature == "v2x_penetration":
                # Get the current V2X penetration rate from the tracker
                self.states[state_feature] = [self.v2x_tracker.penetration_rate]

            elif state_feature == "dtse":
                # Compute the distance-volume relationship (lane-level DTSE)
                max_distance = self.config.getfloat("RL-Observation", "dtse_max_distance")
                granularity = self.config.getfloat("RL-Observation", "dtse_granularity")
                assert max_distance % granularity == 0, "max_distance must be a multiple of granularity"

                def create_empty_bin_list() -> List[int]:
                    return [0 for _ in range(int(max_distance / granularity))]

                index_counter = {i: create_empty_bin_list() for i in range(self.num_indexes)}
                for vehicle in available_vehicles:
                    if vehicle in intersection_vehicles:
                        tls_info = intersection_vehicles[vehicle]
                        tls_distance = tls_info['distance']
                        if tls_distance < max_distance:
                            tls_index = tls_info['index']
                            bin_index = int(tls_distance / granularity)
                            index_counter[tls_index][bin_index] += 1
                self.states[state_feature] = {i: index_counter[i] for i in range(self.num_indexes)}
            
            elif state_feature == "dtse_flattened":
                # Compute the distance-volume relationship (lane-level DTSE)
                max_distance = self.config.getfloat("RL-Observation", "dtse_max_distance")
                granularity = self.config.getfloat("RL-Observation", "dtse_granularity")
                assert max_distance % granularity == 0, "max_distance must be a multiple of granularity"

                def create_empty_bin_list() -> List[int]:
                    return [0 for _ in range(int(max_distance / granularity))]

                index_counter = {i: create_empty_bin_list() for i in range(self.num_indexes)}
                for vehicle in available_vehicles:
                    if vehicle in intersection_vehicles:
                        tls_info = intersection_vehicles[vehicle]
                        tls_distance = tls_info['distance']
                        if tls_distance < max_distance:
                            tls_index = tls_info['index']
                            bin_index = int(tls_distance / granularity)
                            index_counter[tls_index][bin_index] += 1
                self.states[state_feature] = [item for sublist in index_counter.values() for item in sublist]

            elif state_feature == "dtse_space":
                # Compute a space-level DTSE representation
                max_distance = self.config.getfloat("RL-Observation", "dtse_max_distance")
                granularity = self.config.getfloat("RL-Observation", "dtse_granularity")
                assert max_distance % granularity == 0, "max_distance must be a multiple of granularity"

                num_cells = int(max_distance / granularity)
                grid = [[0 for _ in range(num_cells)] for _ in range(num_cells)]
                intersection_center = traci.junction.getPosition(self.junction_name)

                for vehicle in available_vehicles:
                    vehicle_position = traci.vehicle.getPosition(vehicle)
                    distance = ((intersection_center[0] - vehicle_position[0]) ** 2 +
                                (intersection_center[1] - vehicle_position[1]) ** 2) ** 0.5
                    if distance > max_distance:
                        continue

                    normalized_x = (vehicle_position[0] - intersection_center[0]) / max_distance
                    normalized_y = (vehicle_position[1] - intersection_center[1]) / max_distance

                    cell_x = int(((normalized_x + 1.0) / 2.0) * num_cells)
                    cell_x = max(0, min(cell_x, num_cells - 1))
                    cell_y = int(((normalized_y + 1.0) / 2.0) * num_cells)
                    cell_y = max(0, min(cell_y, num_cells - 1))
                    grid[cell_x][cell_y] += 1
                self.states[state_feature] = grid

            elif state_feature == "current_action":
                # Convert current action to one-hot encoding
                action_val = self.current_action
                num_actions = self.num_phases
                one_hot = [1 if i == action_val else 0 for i in range(num_actions)]
                self.states[state_feature] = one_hot

            elif state_feature == "raw_traffic":
                # Gather raw traffic information near the junction
                raw_info: Dict[str, List[float]] = {}
                tls_position = traci.junction.getPosition(self.junction_name)

                for vehicle in available_vehicles:
                    index_one_hot = [0] * self.num_indexes
                    if vehicle in intersection_vehicles:
                        if intersection_vehicles[vehicle]['distance'] < self.raw_traffic_max_distance:
                            tls_index = intersection_vehicles[vehicle]['index']
                            index_one_hot[min(tls_index, len(index_one_hot) - 1)] = 1
                            raw_info[vehicle] = []
                            if self.raw_traffic_speed:
                                raw_info[vehicle].append(traci.vehicle.getSpeed(vehicle) / 13.89)
                            if self.raw_traffic_distance:
                                raw_info[vehicle].append(intersection_vehicles[vehicle]['distance'] / self.raw_traffic_max_distance)
                            if self.raw_traffic_position:
                                raw_info[vehicle].extend([pos / self.raw_traffic_max_distance for pos in vehicle_position])
                            if self.raw_traffic_tls_index:
                                raw_info[vehicle].extend(index_one_hot)
                            assert len(raw_info[vehicle]) == self.raw_traffic_features, "Raw traffic feature mismatch"
                # Limit the number of vehicles by proximity
                sorted_info = dict(
                    sorted(raw_info.items(), key=lambda x: x[1][1] if len(x[1]) > 1 else 0)[: self.raw_traffic_max_vehicles]
                )
                self.states[state_feature] = sorted_info

    def return_state(self) -> Dict[str, Any]:
        """
        Return the latest state of the junction with active features.
        The state is flattened to a list format where necessary.

        Returns:
            A dictionary representing the state.
        """
        flattened_state: Dict[str, Any] = {}
        for feature, value in self.states.items():
            if isinstance(value, dict):
                flattened_state[feature] = list(value.values())
            else:
                flattened_state[feature] = value

        # Pad raw traffic information if necessary
        if "raw_traffic" in flattened_state:
            target_shape = self.multiplier_dict["raw_traffic"]
            placeholder = [0 for _ in range(target_shape[1])]
            while len(flattened_state["raw_traffic"]) < target_shape[0]:
                flattened_state["raw_traffic"].append(placeholder)
        return flattened_state

    def reset_state(self) -> None:
        """
        Reset the stored state and reinitialize active states.
        """
        self.states = OrderedDict()
        self._set_active_states()

    def get_reward(self) -> None:
        """
        Compute and update rewards for the current timestep based on various metrics.
        """
        all_vehicles = traci.vehicle.getIDList()
        relevant_vehicles = [
            vehicle
            for vehicle in all_vehicles
            if traci.vehicle.getNextTLS(vehicle) and traci.vehicle.getNextTLS(vehicle)[0][0] == self.junction_name
        ]

        if "waiting_reward" in self.rewards:
            reward = 0
            waiting_vehicles = [vehicle for vehicle in relevant_vehicles if traci.vehicle.getSpeed(vehicle) < 0.1]
            self.vehicle_waiting_tracker.update(waiting_vehicles)
            for vehicle, time in self.vehicle_waiting_tracker.waiting_times.items():
                reward += -1 - time * self.waiting_factor
            self.rewards["waiting_reward"].append(reward)

        if "deceleration_reward" in self.rewards:
            reward = 0
            for vehicle in relevant_vehicles:
                acceleration = traci.vehicle.getAcceleration(vehicle)
                if acceleration < self.deceleration_threshold:
                    reward += (acceleration - self.deceleration_threshold)
            self.rewards["deceleration_reward"].append(reward)

        if "emission_reward" in self.rewards:
            reward = 0
            for vehicle in relevant_vehicles:
                emission = traci.vehicle.getCO2Emission(vehicle)
                reward -= emission * 1e-6
                assert reward <= 0, f"CO2 emission reward is positive: {reward}"
            self.rewards["emission_reward"].append(reward)

        if "queue_length_reward" in self.rewards:
            reward = 0
            self.rewards["queue_length_reward"].append(reward)

    def return_reward(self) -> Tuple[float, Dict[str, float]]:
        """
        Return the accumulated reward and individual reward components, then reset them.

        Returns:
            A tuple of (total_reward, individual_rewards).
        """
        total_reward = np.sum([np.sum(self.rewards[key]).item() for key in self.rewards.keys()])
        individual_rewards = {key: np.sum(self.rewards[key]).item() for key in self.rewards.keys()}
        self.reset_reward()
        return total_reward, individual_rewards

    def reset_reward(self) -> None:
        """
        Reset the reward history.
        """
        self.rewards = {key: [] for key in self.rewards.keys()}

    def _set_active_states(self) -> None:
        """
        Set up which state features are active based on configuration settings.
        Also defines the multiplier dictionary for reshaping observations.
        """
        rl_obs = self.config._sections["RL-Observation"]
        for option in rl_obs:
            try:
                option_active = self.config.getboolean("RL-Observation", option)
            except ValueError:
                continue  # Non-boolean options are used as specifiers only
            if option_active:
                if option == "volume_tl_index":
                    self.states["volume_tl_index"] = {}
                    self.multiplier_dict["volume_tl_index"] = (self.num_indexes,)
                elif option == "queue_tl_index":
                    self.states["queue_tl_index"] = {}
                    self.multiplier_dict["queue_tl_index"] = (self.num_indexes,)
                elif option == "v2x_penetration":
                    self.states["v2x_penetration"] = []
                    self.multiplier_dict["v2x_penetration"] = (1,)
                elif option == "dtse":
                    self.states["dtse"] = {i: [] for i in range(self.num_indexes)}
                    max_distance = self.config.getfloat("RL-Observation", "dtse_max_distance")
                    granularity = self.config.getfloat("RL-Observation", "dtse_granularity")
                    num_bins = int(max_distance / granularity)
                    self.multiplier_dict["dtse"] = (self.num_indexes, num_bins)
                elif option == "dtse_flattened":
                    self.states["dtse_flattened"] = []
                    max_distance = self.config.getfloat("RL-Observation", "dtse_max_distance")
                    granularity = self.config.getfloat("RL-Observation", "dtse_granularity")
                    num_bins = int(max_distance / granularity)
                    self.multiplier_dict["dtse_flattened"] = (self.num_indexes * num_bins,)
                elif option == "dtse_space":
                    self.states["dtse_space"] = []
                    max_distance = self.config.getfloat("RL-Observation", "dtse_max_distance")
                    granularity = self.config.getfloat("RL-Observation", "dtse_granularity")
                    num_cells = int(max_distance / granularity)
                    self.multiplier_dict["dtse_space"] = (num_cells, num_cells)
                elif option == "current_action":
                    self.states["current_action"] = []
                    self.multiplier_dict["current_action"] = (self.num_phases,)
                elif option == "raw_traffic":
                    self.states["raw_traffic"] = {}
                    self.multiplier_dict["raw_traffic"] = (
                        self.config.getint("RL-Observation", "raw_traffic_max_vehicles"),
                        self.raw_traffic_features,
                    )

    def _add_fco_detections(self, v2x_vehicles: List[str], radius: int = 200) -> List[str]:
        """
        Add detected vehicles to the available V2X vehicles based on the detection method.

        Args:
            v2x_vehicles: List of vehicles from V2X.
            radius: Search radius around the junction.

        Returns:
            A deduplicated list of vehicle IDs.
        """
        junction_position = traci.junction.getPosition(self.junction_name)
        filtered_vehicles = [
            vehicle
            for vehicle in v2x_vehicles
            if (traci.vehicle.getPosition(vehicle)[0] < junction_position[0] + radius
                and traci.vehicle.getPosition(vehicle)[0] > junction_position[0] - radius)
        ]
        detections_dict = self.detector.detect(filtered_vehicles)
        detections = [det for sublist in detections_dict.values() for det in sublist]
        filtered_vehicles.extend(detections)
        return list(set(filtered_vehicles))
