import libsumo as traci
import random
from typing import Tuple, Dict, List, Optional
import configparser
import os
from glosa_rl.GLOSA_gym.observation import VehicleObserver
from collections import OrderedDict


class TlTracker():
    """
    This class tracks upcoming traffic light phases along routes to optimize GLOSA agent calculations.
    
    The class maintains a dictionary `all_tl_phases` that maps traffic light IDs to their predicted phases
    over time. The structure is:
        all_tl_phases[tls_id][time_step] = phase_state
    
    This centralized tracking prevents redundant phase calculations across multiple GLOSA agents.
    """
    def __init__(self, tracking_horizon=100):
        self.tracking_horizon = tracking_horizon
        self.rl_tls = False
        self.tls_rl_interpreter: Optional = None
    
    def reset(self):
        self.tls = traci.trafficlight.getIDList()[0] # TODO: currently only one tl is supporten in the simulation
        self.tl_info = self._get_tl_info()
        self.phases = {index: [] for index in range(12)} # TODO remove hard code
    
    def update(self):
        self.tl_phases = self._get_upcoming_phases()
    
    def _get_tls_on_route(self, vehicle_id):
        return [tls_info[0] for tls_info in traci.vehicle.getNextTLS(vehicle_id)]

    def _get_tl_info(self) -> dict:
        tl_info = {
            'num_indexes': len(traci.trafficlight.getAllProgramLogics(self.tls)[0].phases)
        }
        return tl_info
    
    def _get_upcoming_phases(self) -> Dict[int, List[str]]:
        """
        Get the upcoming phases for the traffic light.
        Will return a dictionary with the indexes as keys and then a list of the upcoming phases as values.
        """
        # if the tls is controlled by an rl agent, the upcoming phases are predicted by the tls rl interpreter
        if self.rl_tls:
            self.phases = self.tls_rl_interpreter.get_upcoming_phases()
        
        # otherwise, the upcoming phases are defined by the logic of the plain tls
        else:
            current_logic = traci.trafficlight.getAllProgramLogics(self.tls)[0]
            current_time = traci.simulation.getTime()
            next_switch = int(traci.trafficlight.getNextSwitch(self.tls) - current_time)
            current_state = traci.trafficlight.getRedYellowGreenState(self.tls)
            current_phase = traci.trafficlight.getPhase(self.tls)

            self.phases = {index: [] for index in range(12)} # TODO remove hard code

            states = []
            for _ in range(next_switch):
                states.append(current_state)

            while len(states) < self.tracking_horizon:
                next_phase = (current_phase + 1) % 4
                for _ in range(int(current_logic.phases[next_phase].duration)):
                    states.append(current_logic.phases[next_phase].state)
            
            # now convert to the index of phases
            for phase in states:
                for index in range(12):
                    self.phases[index].append(phase[index])
            
            # convert the phases to 0/1 instead of r/g
            for index in self.phases:
                self.phases[index] = [0 if phase == 'r' else 1 for phase in self.phases[index]]
    
    
    def _get_current_logic(self, logic, program):
        for log in logic:
            if log.programID == program:
                return log

class AgentTracker:
    """Manages information about multiple agents in the simulation.
    
    This class handles the tracking and management of both learning and non-learning
    agents in the simulation, including their states, positions, and types. It maintains
    a list of active vehicles and their corresponding observers, and handles the dynamic
    addition and removal of agents as vehicles enter and exit the simulation.
    
    Attributes:
        agents (Dict[str, VehicleObserver]): Dictionary mapping vehicle IDs to their observers
        current_vehicles (List[str]): List of vehicle IDs currently in the simulation
        penetration_rate (float): Ratio of learning to non-learning agents (0.0 to 1.0)
        config (ConfigParser): Configuration parameters for the simulation
        tl_info_manager (TlObserver): Traffic light information manager
    """    
    def __init__(self, config: configparser.ConfigParser, tl_info_manager: TlTracker, add_ego: bool = False):
        """Initialize the agent observer.
        
        Args:
            config (ConfigParser, optional): Configuration containing multi-agent parameters
        """
        self.config = config
        self.agents = OrderedDict()
        self.current_vehicles = []
        self.penetration_rate = None
        self.update_time = None
        self.tl_info_manager = tl_info_manager
        self.traffic_light = 'J2'
        self.add_ego = add_ego
        # get the distance after the tl where the agents are filtered out
        self.post_tl_distance = config.getfloat('Simulation', 'post_tl_distance')
        
    def reset(self, penetration_rate: float) -> None:
        """Reset the observer with a new penetration rate.
        Args:
            penetration_rate (float): New ratio of learning to non-learning agents
        """
        self.agents.clear()
        self.penetration_rate = penetration_rate
    
    def update_agents(self) -> None:
        self.update_time = traci.simulation.getTime()

        # Get current vehicles in simulation
        all_vehicles = traci.vehicle.getIDList()
        
        # Find new vehicles that have entered the simulation
        new_vehicles = [vid for vid in all_vehicles if vid not in self.current_vehicles]

        # if ego is added, add it to the list of new vehicles
        if self.add_ego:
            if 'ego' in new_vehicles:
                self.add_agent('ego')
        
        # Process new vehicles
        for vehicle in new_vehicles:
            if random.random() < self.penetration_rate:
                self.add_agent(vehicle)
            self.current_vehicles.append(vehicle)
        
        # Remove vehicles that have left the simulation
        departed_vehicles = [v for v in self.current_vehicles if v not in all_vehicles]
        for vehicle in departed_vehicles:
            self.current_vehicles.remove(vehicle)
            if vehicle in self.agents:
                self.agents.pop(vehicle)
        
        # Update the agent information
        for vehicle in self.agents:
            self.update_agent_information(vehicle)
        
        # Additionally remove agents that past the tl (and the post tl distance)
        for vehicle in list(self.agents.keys()):
            if self.agents[vehicle]['passed_tl'] and self.agents[vehicle]['distance_driven'] > self.agents[vehicle]['distance_to_tl'] + self.post_tl_distance:
                self.agents.pop(vehicle)
    
    def add_agent(self, vehicle_id: str) -> None:
        self.agents[vehicle_id] = {
            'observer': VehicleObserver(self.config, self.tl_info_manager, self, vehicle_id) if vehicle_id != 'ego' else None, # do not create a new observer for the ego vehicle (is created in the environment)
            'passed_tl': False,
        }
    
    def update_agent_information(self, vehicle_id: str) -> None:
        next_tls = traci.vehicle.getNextTLS(vehicle_id)
        if len(next_tls) == 0 or next_tls[0][0] != self.traffic_light:
            if not self.agents[vehicle_id]['passed_tl']:
                self.agents[vehicle_id]['passed_tl'] = True
                self.agents[vehicle_id]['distance_to_tl'] = self.agents[vehicle_id]['distance_driven'] if 'distance_driven' in self.agents[vehicle_id] else 0
            self.agents[vehicle_id]['distance_driven'] = traci.vehicle.getDistance(vehicle_id)
        else:
            self.agents[vehicle_id]['distance_driven'] = traci.vehicle.getDistance(vehicle_id)
            self.agents[vehicle_id]['distance_to_tl'] = next_tls[0][2]
