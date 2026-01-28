import configparser
import itertools
import logging
from collections import OrderedDict, deque
from typing import Any, Dict, List, Tuple, Union, Callable
import numpy as np

import libsumo as traci


from glosa_rl.GLOSA_gym.state_extractors import get_preceding_vehicles, get_next_green_red_switch, get_blocking_cars, get_phases_index
from glosa_rl.GLOSA_gym.reward import RewardHandler

MAX_DISTANCE = 500 # m
MAX_SPEED = 13.89 # m/s

DTSE_granularity = 10 # m

def get_traffic_on_index(tls_index: int, glosa_only: bool = False, glosa_vehicle_ids: List[str] = None) -> List[str]:
    """
    Get the traffic on the given traffic light index.
    """
    all_vehicles = traci.vehicle.getIDList()
    traffic = [0 for _ in range(int(MAX_DISTANCE/DTSE_granularity))]
    for vehicle in all_vehicles:
        if glosa_only and vehicle not in glosa_vehicle_ids:
            continue
        next_tls = traci.vehicle.getNextTLS(vehicle)
        if len(next_tls) > 0:
            if next_tls[0][1] == tls_index:
                traffic[int(next_tls[0][2]//DTSE_granularity)] += 1
    return traffic


class VehicleObserver:
    """
    Class to get the state and rewards from the environment/ego vehicle
    """
    def __init__(self, config: configparser.ConfigParser, tl_info_manager: Callable, vehicle_info_manager: Callable, vehicle_id: str, normalize_observations: bool = True):
        self.normalize_observations = normalize_observations
        self.config = config
        self.vehicle_id = vehicle_id
        self.tl_info_manager = tl_info_manager
        self.vehicle_info_manager = vehicle_info_manager

        # Initialize reward settings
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
            if self.raw_traffic_type:
                self.raw_traffic_features = 3
            if self.raw_traffic_speed:
                self.raw_traffic_features += 1
            if self.raw_traffic_distance:
                self.raw_traffic_features += 1
        
        # additonal configs that are used for the state extraction
        self.phase_sequence_len = config.getint("Simulation", "len_up_phases")
        
        # initialize the raw traffic observation parameters
        self._set_active_states()
        
        # Cache for traci calls to improve performance
        self.cache = {
            'next_tls': None,
            'speed': None,
            'leader': None,
            'preceding_vehicles': {},
            'following_vehicles': {},
            'current_time': None,
        }
        
        self.cache_timestamp = 0  # To track when cache was last updated

        # get current config values for the vehicle
        self.max_speed = config.getfloat('GLOSA_general', 'max_speed')
        self.max_acc = config.getfloat('GLOSA_general', 'max_acceleration')
        self.vehicle_type = config.get('Simulation', 'vehicle_type')
    
    def refresh_cache(self):
        """Update cached values that are frequently accessed"""
        current_time = traci.simulation.getTime()
        
        # Only update cache if simulation time has changed
        if self.cache_timestamp != current_time:
            self.cache['current_time'] = current_time
            self.cache['speed'] = traci.vehicle.getSpeed(self.vehicle_id)
            self.cache['acceleration'] = traci.vehicle.getAcceleration(self.vehicle_id)
            self.cache['next_tls'] = traci.vehicle.getNextTLS(self.vehicle_id)
            self.cache['distance'] = -1 if len(self.cache['next_tls']) == 0 else self.cache['next_tls'][0][2]
            self.cache_timestamp = current_time
            preceding_vehicles, following_vehicles = get_preceding_vehicles(0, self.vehicle_id)
            self.cache['preceding_vehicles'] = preceding_vehicles
            self.cache['following_vehicles'] = following_vehicles
            if len(self.cache['next_tls']) > 0:
                self.cache['traffic'] = get_traffic_on_index(tls_index=self.cache['next_tls'][0][1])
                self.cache['glosa_traffic'] = get_traffic_on_index(tls_index=self.cache['next_tls'][0][1], glosa_only=True, glosa_vehicle_ids=list(self.vehicle_info_manager.agents.keys()))
            else:
                self.cache['traffic'] = [0 for _ in range(int(MAX_DISTANCE/DTSE_granularity))]
                self.cache['glosa_traffic'] = [0 for _ in range(int(MAX_DISTANCE/DTSE_granularity))]
    
    def get_speed(self):
        """Get current vehicle speed from cache or update if needed"""
        if self.cache['speed'] is None:
            self.cache['speed'] = traci.vehicle.getSpeed(self.vehicle_id)
        return self.cache['speed']
    
    def get_next_tls(self, depth=0):
        """Get next traffic light info from cache or update if needed"""
        if self.cache['next_tls'] is None:
            self.cache['next_tls'] = traci.vehicle.getNextTLS(self.vehicle_id)
        
        if len(self.cache['next_tls']) > depth:
            return self.cache['next_tls'][depth]
        return None
    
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
        merged_dict = self.states.copy()

        # flatten all values that are not "raw_traffic"
        for key, val in merged_dict.items():
            if key != "raw_traffic":
                if isinstance(val, list):
                    if isinstance(val[0], list):
                        merged_dict[key] = val[-1]
                    else:
                        merged_dict[key] = [val[-1]]

        # Pad raw traffic information if necessary
        if "raw_traffic" in merged_dict:
            target_shape = self.multiplier_dict["raw_traffic"] # (max_vehicles, features)
            placeholder = [0 for _ in range(target_shape[1])]
            merged_dict["raw_traffic"] = list(merged_dict["raw_traffic"].values())
            while len(merged_dict["raw_traffic"]) < target_shape[0]:
                merged_dict["raw_traffic"].append(placeholder) # (max_vehicles, features)
        
        # reset the state
        self.reset_state()
        return merged_dict
    
    def reset_state(self) -> None:
        """
        Reset the stored state and reinitialize active states.
        """
        self.states = OrderedDict()
        self._set_active_states()
        # Clear cache when resetting state
        self.cache = {
            'next_tls': None,
            'speed': None,
            'leader': None,
            'preceding_vehicles': {},
            'following_vehicles': {},
            'tl_phases': {},
            'current_time': None,
        }
        self.cache_timestamp = 0

    def get_reward(self) -> float:
        self.reward_handler.update({self.vehicle_id: self.cache, **self.cache['following_vehicles']})
    
    def return_reward(self) -> Tuple[float, Dict[str, float]]:
        return self.reward_handler.return_reward()
    
    def get_dtse(self, distance: float, preceding_vehicles: List[tuple], max_distance: int=350, dtse_size: int=5, agents: Union[None, list]=None) -> List[int]:
        assert max_distance%dtse_size == 0 and max_distance > 0 and dtse_size > 0
        agents = [agent.id for agent in agents] if agents is not None else None
        # create the dtse list with the size of max_distance/dtse_size
        dtse = [0 for _ in range(int(max_distance/dtse_size))]
        distance_enty = distance // dtse_size
        # set all values to -1 if the distance is smaller than the dtse_size
        dtse[int(distance_enty):] = itertools.repeat(-1, len(dtse) - int(distance_enty))
        # assign the values of the preceeding vehicles to 1
        for veh_id, veh_distance in preceding_vehicles.items():
            if agents is None or veh_id in agents:
                if veh_distance > max_distance:
                    dtse[int(max_distance//dtse_size)-1] = 1
                else:
                    dtse[int(veh_distance//dtse_size)] = 1
        return dtse

    
    def _set_active_states(self) -> None:
        """
        Set up which state features are active based on configuration settings.
        Also defines the multiplier dictionary for reshaping observations.
        """
        rl_obs = self.config._sections["RL-Observation"]
        single_states = {}
        for option in rl_obs:
            try:
                option_active = self.config.getboolean("RL-Observation", option)
            except:
                try: 
                    option_active = self.config.getint("RL-Observation", option)
                except:
                    pass # is a list or a dict
            if option_active:
                if option == "distance":
                    single_states["distance"] = []
                    self.multiplier_dict["distance"] = (1,)
                elif option == "speed":
                    single_states["speed"] = []
                    self.multiplier_dict["speed"] = (1,)
                elif option == "phase_sequence":
                    single_states["phase_sequence"] = []
                    self.multiplier_dict["phase_sequence"] = (self.phase_sequence_len,)
                elif option == "traffic":
                    single_states["traffic"] = []
                    self.multiplier_dict["traffic"] = (int(MAX_DISTANCE/DTSE_granularity),)
                elif option == "glosa_traffic":
                    single_states["glosa_traffic"] = []
                    self.multiplier_dict["glosa_traffic"] = (int(MAX_DISTANCE/DTSE_granularity),)
                elif option == "raw_traffic":
                    single_states["raw_traffic"] = {}
                    self.multiplier_dict["raw_traffic"] = (self.config.getint("RL-Observation", "raw_traffic_max_vehicles"), 
                                                           self.raw_traffic_features)
        self.states = single_states.copy()
    
    def _get_feature_states(self) -> None:
        """
        Get the feature states for the current state.
        """
        for feature in self.states:
            if feature == 'speed':
                if self.normalize_observations:
                    self.states[feature].append(np.clip(self.cache['speed'] / MAX_SPEED, 0, 1))
                else:
                    self.states[feature].append(self.cache['speed'])
            elif feature == 'distance':
                next_tls = self.cache['next_tls']
                distance = next_tls[0][2] if len(next_tls) > 0 else 0
                if self.normalize_observations:
                    self.states[feature].append(np.clip(distance / MAX_DISTANCE, 0, 1))
                else:
                    self.states[feature].append(distance)
            elif feature == 'phase_sequence':
                next_tls = self.cache['next_tls']
                if len(next_tls) > 0:
                    next_index = next_tls[0][1]
                    self.states[feature].append(self.tl_info_manager.phases[next_index][:self.phase_sequence_len])
                    if len(self.states[feature][-1]) < self.phase_sequence_len:
                        self.states[feature][-1].extend([1 for _ in range(self.phase_sequence_len - len(self.states[feature][-1]))])
                else:
                    self.states[feature].append([1 for _ in range(self.phase_sequence_len)])
            elif feature == 'traffic':
                self.states[feature].append(self.cache['traffic'])
            elif feature == 'glosa_traffic':
                self.states[feature].append(self.cache['glosa_traffic'])
    
    def _get_raw_states(self) -> None:
        """
        Get the raw states from the sumo simulation.
        """
        # Skip if raw_traffic is not needed
        if 'raw_traffic' not in self.states:
            return
        else:
            raw_info: Dict[str, List[float]] = {}

            relevant_vehicles = list(self.cache['preceding_vehicles'].keys()) + list(self.cache['following_vehicles'].keys()) + [self.vehicle_id]
            
            # Get data for all relevant vehicles in one batch
            for vehicle in relevant_vehicles:
                raw_info[vehicle] = []
                next_tls = traci.vehicle.getNextTLS(vehicle)
                
                if not next_tls:
                    raw_info[vehicle] = [0] * self.raw_traffic_features
                    continue
                    
                # Build feature vector for this vehicle
                if self.raw_traffic_speed:
                    raw_info[vehicle].append(traci.vehicle.getSpeed(vehicle) / 13.89) # n
                if self.raw_traffic_distance:
                    raw_info[vehicle].append(next_tls[0][2])
                if self.raw_traffic_type:
                    raw_info[vehicle].extend([1, 0, 0])  # Assuming vehicle type encoding
                
                assert len(raw_info[vehicle]) == self.raw_traffic_features, f"Raw traffic features for {vehicle} are not the same as the raw_traffic_features: {len(raw_info[vehicle])} != {self.raw_traffic_features}"
            
            # Limit vehicles by proximity (sort by distance if available)
            if self.raw_traffic_distance:
                sorted_info = dict(
                    sorted(raw_info.items(), key=lambda x: x[1][1] if len(x[1]) > 1 else 0)
                    [:self.raw_traffic_max_vehicles]
                )
            else:
                # If distance not used, just take first N vehicles
                sorted_info = {k: raw_info[k] for k in list(raw_info.keys())[:self.raw_traffic_max_vehicles]}
            
            # Ensure ego vehicle is included
            if self.vehicle_id in sorted_info:
                # Move ego vehicle to first position
                ego_info = sorted_info.pop(self.vehicle_id)
                reordered_info = OrderedDict({self.vehicle_id: ego_info})
                reordered_info.update(sorted_info)
                self.states['raw_traffic'] = reordered_info
            else:
                raise ValueError(f"Ego vehicle {self.vehicle_id} is not in the sorted list of relevant vehicles")


if __name__ == '__main__':
    raise NotImplementedError("This module is not meant to be run as a standalone script")  
else:
    log = logging.getLogger("__main__." + __name__)