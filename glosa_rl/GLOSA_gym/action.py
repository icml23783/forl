import configparser
from scipy.stats import norm
import random
import numpy as np
import libsumo as traci
from typing import Union, Optional


def map_values(original_value: float, new_min: float, new_max: float, original_min: float = -1, original_max: float = 1) -> float:
    """
    This function maps the values of the action space to the values of the speed range
    :param original_value: value to be mapped
    :param new_min: minimum of the speed range
    :param new_max: maximum of the speed range
    """
    mapped_value = ((original_value - original_min) / (original_max - original_min)) * (new_max - new_min) + new_min
    return mapped_value


def execute(x, function: Union[str, None] = None) -> bool:
    """
    This function tries to imite the human response time by executing an action with a certain probability depending on the
    last time an action was executed.
    :param x: time since last update
    :param function: function to determine if action should be executed
    :return: True if execution of action should be performed else False
    """
    rand = random.random()

    # always execute action
    if function == 'None' or function is None:
        return True

    # cumulated density function according to https://ieeexplore.ieee.org/document/9829229
    elif function == 'cdf':
        mu = 4.8
        sigma = 2.5
        threshold = norm.cdf(x, mu, sigma)

    # linear increase of probability to execute action
    elif function == 'linear':
        if x <= 5:
            slope = (0.75 - 0.2) / 5
            threshold = 0.2 + slope * x
        else:
            threshold = 0.75
    else:
        raise ValueError('execution function not defined')

    if rand <= threshold:
        return True
    else:
        return False

class ActionDefinition():
    def __init__(self, config: configparser.ConfigParser):
        self.action_definition = self._get_action_definition(config)
        assert self.action_definition in ['speed', 'acceleration'], 'action_definition must be either speed or acceleration'
        self.min_speed = config.getfloat('GLOSA_general', 'min_speed')
        self.max_deceleration = config.getfloat('GLOSA_general', 'max_deceleration')
        self.max_acceleration = config.getfloat('GLOSA_general', 'max_acceleration')
        self.max_speed = config.getfloat('GLOSA_general', 'max_speed')

        self.last_update = 0
        self.execution_funciton = config.get('GLOSA_general', 'execution_function')
    
    def _get_action_definition(self, config: configparser.ConfigParser) -> str:

        return config.get('GLOSA_general', 'action_type')
    

    def set_action(self, action: float, vehicle_id: str='ego') -> None:
        """
        This function sets the action of the ego vehicle according to the action definition.
        :param action: action to be executed with in the range of -1 to 1
        :param vehicle_id: id of the vehicle the action should be executed on
        :param pre_eval: flag to indicate if the simulation is currently in the pre evaluation phase
        """
        if self.action_definition == 'speed':
            self._set_speed(action, vehicle_id)
        elif self.action_definition == 'acceleration':
            self._set_acceleration(action, vehicle_id)
        else:
            raise ValueError('Action definition not defined')
    
    def _set_speed(self, action: float, vehicle_id: str) -> None:
        """
        This function sets the speed of the ego vehicle according to the action definition.
        :param action: action to be executed with in the range of -1 to 1
        :param vehicle_id: id of the vehicle the action should be executed on
        """
        if isinstance(action, list):
            assert len(action) == 1, 'Action must be a single value'
            action = action[0]
        if isinstance(action, np.ndarray):
            assert len(action) == 1, 'Action must be a single value'
            action = action[0].item()
        
        # set the max and min deceleration of the ego vehicle according to the configuation
        traci.vehicle.setDecel(vehicle_id, self.max_deceleration)
        traci.vehicle.setAccel(vehicle_id, self.max_acceleration)

        # map the actions to the speed range
        speed = map_values(action, self.min_speed, self.max_speed)

        # check if speed should be executed according to the execution function
        if execute(self.last_update, function=self.execution_funciton):
            traci.vehicle.setSpeed(vehicle_id, speed)
            self.last_update = 0
        else:
            self.last_update += 1
    
    def _set_acceleration(self, action: float, vehicle_id: str) -> None:
        """
        This function sets the speed of the ego vehicle according to the action definition.
        :param action: action to be executed with in the range of -1 to 1
        :param vehicle_id: id of the vehicle the action should be executed on
        """
        if isinstance(action, list):
            assert len(action) == 1, 'Action must be a single value'
            action = action[0]
        if isinstance(action, np.ndarray):
            assert len(action) == 1, 'Action must be a single value'
            action = action[0].item()
        acceleration = map_values(action, self.max_deceleration, self.max_acceleration)  # map the actions to the acceleration range

        # current_speed = traci.vehicle.getSpeed('ego') #Gets the speed in m/s for the named vehicle within the last step.
        # if current_speed <= self.min_speed and acc < 0: #TODO: Erforderlich, falls Einhaltung der minimalen Geschwindigkeit von 6.94
        #    pass # do nothing
        # else:
        traci.vehicle.setAcceleration(vehicle_id, acceleration,
                                      1)  # Sets the acceleration in m/s^2 for the named vehicle and the given duration.


class TlActionDefinition():
    def __init__(self, traffic_light_id: str):
        self.traffic_light_id = traffic_light_id
    
    def _set_green_phase(self, current_action: int) -> None:
        """
        This function sets the green phase for the traffic light.
        :param current_action: current action of the traffic light
        """
        traci.trafficlight.setPhase(self.traffic_light_id, int(current_action))
    
    def _set_yellow_phase(self, previous_action: int) -> None:
        """
        This function sets the yellow phase for the traffic light.
        :param previous_action: previous action of the traffic light
        """
        traci.trafficlight.setPhase(self.traffic_light_id, int(previous_action * 3 + 1))
    
    def _set_red_phase(self, previous_action: int) -> None:
        """
        This function sets the red phase for the traffic light.
        :param previous_action: previous action of the traffic light
        """
        traci.trafficlight.setPhase(self.traffic_light_id, int(previous_action * 3 + 2))
        
        
        
