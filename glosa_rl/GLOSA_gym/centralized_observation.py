import configparser
import itertools
import logging
import sys
from collections import OrderedDict, deque
from typing import Any, Dict, List, Tuple, Union, Callable

import libsumo as traci
import numpy as np

from GLOSA_gym.reward import RewardHandler

class CentralizedVehicleObserver:
    """
    Class to track the state of all vehicles in approaching the traffic light in a centralized manner.
    """
    def __init__(self, config: configparser.ConfigParser, tl_info_manager: Callable, vehicle_info_manager: Callable):
        self.config = config
        self.tl_info_manager = tl_info_manager
        # TODO: remove this to a implementation that catches the information from the tl tracker however at this point the sumo simulation is not running which does not make it straightforward to do
        self.tl_id = 'J2'
        self.num_indexes = 12
        self.num_phases = 4  
        self.vehicle_info_manager = vehicle_info_manager

        self.glosa_active_edges = self.config.get("Simulation", "glosa_edges").split(" ")
        self.emission_type = self.config.get("Simulation", "vehicle_type")

        # Initialize the reward handler
        self.reward_handler = RewardHandler(config, vehicle_info_manager)

        # Initialize the state storage
        self.states = {} # stores the state values in one environment step
        self.multiplier_dict = {}
        
        # initialize the raw traffic observation parameters
        raw_traffic_options = [opt for opt in self.config._sections["RL-Observation"] if opt.startswith("raw_traffic_")]
        if any(raw_traffic_options):
            self.raw_traffic_features = 0
            self.raw_traffic_max_vehicles = config.getint("RL-Observation", "raw_traffic_max_vehicles")
            self.raw_traffic_speed = config.getboolean("RL-Observation", "raw_traffic_speed")
            self.raw_traffic_distance = config.getboolean("RL-Observation", "raw_traffic_distance")
            self.raw_traffic_type = config.getboolean("RL-Observation", "raw_traffic_type")
            self.raw_traffic_index = config.getboolean("RL-Observation", "raw_traffic_index")
            if self.raw_traffic_type:
                self.raw_traffic_features += 1
            if self.raw_traffic_speed:
                self.raw_traffic_features += 1
            if self.raw_traffic_distance:
                self.raw_traffic_features += 1
            if self.raw_traffic_index:
                self.raw_traffic_features += 1
        
        # initialize the raw traffic observation parameters
        self._set_active_states()
        
        # Cache for traci calls to improve performance
        self.cache = {
            'current_time': None,
        }

        self.vehicles_cache = {}
        
        self.cache_timestamp = 0  # To track when cache was last updated

    
    def refresh_cache(self):
        """Update cached values that are frequently accessed"""
        current_time = traci.simulation.getTime()
        
        # Only update cache if simulation time has changed
        self.cache['current_time'] = current_time
        self.cache_timestamp = current_time

        # Get the information of all the vehicles in the simulation (ones approaching the traffic light)
        current_vehicles = traci.vehicle.getIDList()
        for id in current_vehicles:
            next_tls = traci.vehicle.getNextTLS(id)
            if len(next_tls) > 0:
                if next_tls[0][0] == self.tl_id:
                    self.vehicles_cache[id] = {
                        'speed': traci.vehicle.getSpeed(id),
                        'distance': next_tls[0][2],
                        'type': 1 if id in self.vehicle_info_manager.agents else 0,
                        'index': next_tls[0][1],
                        'edge': traci.vehicle.getRoadID(id), 
                        'acceleration': traci.vehicle.getAcceleration(id)
                    }
    
    def get_state(self) -> None:
        """
        Get the state from the environment.
        """
        # Refresh the cache to ensure we have the latest data
        self.refresh_cache()
        
        # Get all features in one pass
        self._get_feature_states()
        self._get_raw_states()

    def return_state(self) -> Dict[str, Any]:
        """
        Return the latest state of the junction with active features.
        The state is flattened to a list format where necessary.

        Returns:
            A dictionary representing the state.
        """
        merged = {}
        for feature in self.states:
            if isinstance(self.states[feature], dict):
                merged[feature] = []
                for sub_feature in self.states[feature]:
                    merged[feature].append(self.states[feature][sub_feature])
            else:
                merged[feature] = self.states[feature]


        # Pad raw traffic information if necessary
        if "raw_traffic" in merged:
            target_shape = self.multiplier_dict["raw_traffic"]
            placeholder = [0 for _ in range(target_shape[1])]
            while len(merged["raw_traffic"]) < target_shape[0]:
                merged["raw_traffic"].append(placeholder)
        
        # reset the state
        self.reset_state()
        return merged
    
    def reset_state(self) -> None:
        """
        Reset the stored state and reinitialize active states.
        """
        self.states = OrderedDict()
        self._set_active_states()
        # Clear cache when resetting state
        self.cache = {
            'current_time': None,
        }
        self.vehicles_cache = {}
        self.cache_timestamp = 0

    def get_reward(self) -> float:
        self.reward_handler.update(self.vehicles_cache)
    
    def return_reward(self) -> Tuple[float, Dict[str, float]]:
        return self.reward_handler.return_reward()
        
    def _set_active_states(self) -> None:
        """
        Set up which state features are active based on configuration settings.
        Also defines the multiplier dictionary for reshaping observations.
        """
        rl_obs = self.config._sections["RL-Observation"]
        single_states = {}
        
        for option in rl_obs:
            # Try to get option value as boolean or int
            option_value = None
            try:
                option_value = self.config.getboolean("RL-Observation", option)
            except ValueError:
                try:
                    option_value = self.config.getint("RL-Observation", option) 
                except ValueError:
                    continue # Skip if option is a list/dict
                    
            if not option_value:
                continue
                
            # Handle active options
            if option == "phase_sequence":
                single_states["phase_sequence"] = []
                phase_sequence_length = self.config.getint("Simulation", "len_up_phases")
                self.multiplier_dict["phase_sequence"] = (self.num_indexes, phase_sequence_length)
            
            if option == "current_tl_action":
                single_states["current_tl_action"] = []
                self.multiplier_dict["current_tl_action"] = (self.num_indexes,) 
                
            elif option == "raw_traffic":
                single_states["raw_traffic"] = {}
                max_vehicles = self.config.getint("RL-Observation", "raw_traffic_max_vehicles")
                self.multiplier_dict["raw_traffic"] = (max_vehicles, self.raw_traffic_features)

                single_states["id_mapping"] = {}
                self.multiplier_dict["id_mapping"] = (max_vehicles,)
                
        self.states = single_states
    
    def _get_feature_states(self) -> None:
        """
        Get the feature states for the current state.
        """
        for feature in self.states:
            if feature == 'phase_sequence':
                phase_information = {}
                
                for index in range(self.num_indexes):
                    phase_information[index] = self.tl_info_manager.phases[index]
                    
                self.states[feature] = phase_information
            
            if feature == 'current_tl_action':
                assert hasattr(self, 'current_tl_action'), 'Current tl action is not set'
                one_hot = [0 for _ in range(self.num_indexes)]
                if self.current_tl_action != -1:
                    one_hot[int(self.current_tl_action)] = 1
                self.states[feature] = one_hot
    
    def _get_raw_states(self) -> None:
        """
        Get the raw states from the sumo simulation.
        """
        # Skip if raw_traffic is not needed
        raw_traffic_needed = False
        if 'raw_traffic' in self.states:
            raw_traffic_needed = True   
        
        if not raw_traffic_needed:
            return
        
        raw_info: Dict[str, List[float]] = {}
        
        # Get data for all relevant vehicles in one batch
        for id in self.vehicles_cache:
            raw_info[id] = []
                
            # Build feature vector for this vehicle
            if self.raw_traffic_speed:
                raw_info[id].append(self.vehicles_cache[id]['speed'] / 13.89)
            if self.raw_traffic_distance:
                raw_info[id].append(self.vehicles_cache[id]['distance'])
            if self.raw_traffic_type:
                raw_info[id].append(self.vehicles_cache[id]['type'])
            if self.raw_traffic_index:
                raw_info[id].append(self.vehicles_cache[id]['index'])
        
        self.states['raw_traffic'] = raw_info

        # add the indexes of the agents within the raw_traffic state that are agents
        current_id_mapping =  [0 for _ in range(self.raw_traffic_max_vehicles)]
        for index, id in enumerate(raw_info.keys()):
            if id in self.vehicle_info_manager.agents:
                if index < self.raw_traffic_max_vehicles:
                    current_id_mapping[index] = 1
        self.states['id_mapping'] = current_id_mapping

if __name__ == '__main__':
    raise NotImplementedError("This module is not meant to be run as a standalone script")  
else:
    log = logging.getLogger("__main__." + __name__)