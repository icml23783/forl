import os
import xml.etree.ElementTree as ET
from typing import List, Union, Optional
import numpy as np

import libsumo as traci

class TlsPredictionInterpreter:
    """Interprets and predicts traffic light signal states based on RL agent actions.
    
    This class converts RL agent actions into predicted traffic light phase sequences.
    It reads the traffic light definition from SUMO network files and maintains the
    current state of the traffic light system. The class supports both deterministic
    and probabilistic predictions of upcoming phases.
    
    Attributes:
        config (dict): Configuration parameters for the traffic light system
        green_duration (int): Duration of green phases in simulation steps
        yellow_duration (int): Duration of yellow phases in simulation steps
        red_duration (int): Duration of red phases in simulation steps
        skip_yellow_red (bool): Whether to skip yellow and red phases (not implemented)
        net_file (str): Path to the SUMO network file
        intersection (str): ID of the intersection being controlled
        tls_definition (dict): Mapping of phase indices to their signal states
        num_indexes (int): Number of signal groups in the traffic light
        current_actions (List[int]): Current and predicted actions from the RL agent
        time_since_update (int): Time steps since last action update
        probabilistic (bool): Whether to use probabilistic predictions
    """
    
    def __init__(
        self,
        config: dict,
        net_file: str,
        intersection: str,
        forecasting_output: str = 'deterministic',
    ):
        """Initialize the traffic light prediction interpreter.
        
        Args:
            config (dict): Configuration containing simulation parameters
            net_file (str): Path to the SUMO network file
            intersection (str): ID of the intersection to control
            forecasting_output (str, optional): Type of forecasting output. Defaults to 'deterministic'.
        """
        self.config = config
        self.green_duration = config.getint('simulation', 'green_duration')
        self.yellow_duration = config.getint('simulation', 'yellow_duration')
        self.red_duration = config.getint('simulation', 'red_duration')
        self.skip_yellow_red = config.getboolean('simulation', 'skip_yellow_red')
        assert self.skip_yellow_red is True, "Skip yellow and red is not implemented yet"   
        
        self.net_file = net_file
        self.intersection = intersection
        self.tls_definition = self.get_tls_definition()
        self.num_indexes = len(self.tls_definition[0])

        self.current_actions: List[int] = []  # Set by wrapper's step function
        self.time_since_update = 0
        self.forecasting_output = forecasting_output
    
    def set_actions(self, actions: List[int]):
        """Update the current and predicted actions from the RL agent.
        
        Args:
            actions (List[int]): List of current and predicted phase indices
        """
        self.current_actions = actions
        self.time_since_update = 0


    def get_tls_definition(self) -> dict:
        """Read and parse the traffic light definition from the SUMO network file.
        
        Returns:
            dict: Mapping of phase indices to their signal states
            
        Raises:
            ValueError: If the traffic light definition is not found in the network file
        """
        # net_file_path = os.path.join('sumo_sim', 'nets', self.net_file)
        net_file_path = os.path.join("tls_rl", "sumo_sim", "nets", self.net_file)
        tree = ET.parse(net_file_path)
        root = tree.getroot()
        
        for tl in root.findall('tlLogic'):
            if tl.get('id') == self.intersection:
                tls_definition = {}
                for index, phase in enumerate(tl.findall('phase')):
                    tls_definition[index] = phase.get('state').lower()
                return tls_definition
                
        raise ValueError(f"TLS definition not found for intersection {self.intersection}")

    def get_upcoming_phases(self) -> Union[List[int], List[float]]:
        """Generate predicted phase sequences for each signal group.
        
        This method converts the current and predicted actions into a sequence of
        traffic light states for each signal group. The states are represented as
        binary values (0 for red, 1 for green).
        
        Returns:
            Union[List[int], List[float]]: Dictionary mapping signal group indices to
                their predicted phase sequences. Each sequence is a list of binary values
                representing red (0) or green (1) states.
        """
        # Generate state sequence for current and predicted actions
        states = []
        remaining_green = self.green_duration - self.time_since_update
        if isinstance(self.current_actions, np.ndarray):
            self.current_actions = self.current_actions.tolist()
        if self.forecasting_output in ['deterministic', 'deterministic_sap']:
            states.extend([self.tls_definition[self.current_actions[0]]] * remaining_green)
            
            # Add states for predicted future actions
            for action in self.current_actions[1:]:
                states.extend([self.tls_definition[action]] * self.green_duration)
            
            # Extract phase sequences for each signal group
            phases = {index: [] for index in range(self.num_indexes)}
            for index in range(self.num_indexes):
                phases[index] = [0 if state[index] == 'r' else 1 for state in states]
            
            
        elif self.forecasting_output == 'probabilities':
            """
            If the actions are probabilities, we output the probability that the index is green given the current state
            """
            # check if the probs are given as numpy array and if so convert them to a list
            if isinstance(self.current_actions[0], np.ndarray):
                self.current_actions = [probs.tolist()[0] for probs in self.current_actions]
            
            # first we need to find the action where the indexes are green # TODO: currently only implemented that a singel action gives green for each index
            green_index_action_mapping = {index: None for index in range(self.num_indexes)}
            for index in range(self.num_indexes):
                for action in range(len(self.current_actions)):
                    if self.tls_definition[action][index] == 'g':
                        green_index_action_mapping[index] = action
                        break
            if None in green_index_action_mapping.values():
                raise ValueError(f"No green action found for index {index} in the current state {self.tls_definition[self.current_actions[0]]}")
            
            prob_phase_sequences = {index: [] for index in range(self.num_indexes)}
            # the current action is set with the highest probability
            set_action = np.argmax(self.current_actions[0]).item()
            for index, prob_phase_sequence in prob_phase_sequences.items():
                prob_phase_sequence.extend([1 if self.tls_definition[set_action][index] == 'g' else 0] * (self.green_duration - self.time_since_update))
                for prob_actions in self.current_actions[1:]:
                    prob_phase_sequence.extend([prob_actions[green_index_action_mapping[index]]] * self.green_duration)
            
            phases = prob_phase_sequences

        elif self.forecasting_output == 'feature_hooking':
            # we pass the pseudo phases, i.e. the hooked features as phases
            phases = self.current_actions[0]

        self.time_since_update += 1
        return phases
