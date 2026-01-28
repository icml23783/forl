from typing import Callable, Dict, Tuple
import configparser
import gymnasium as gym
import numpy as np
import torch

class BaseWrapper:
    """Base class for all agent wrappers."""
    def __init__(self, agent: Callable):
        self.agent = agent

    def predict(self, state: gym.spaces.Dict, **kwargs):
        """Base predict method that should be overridden by subclasses."""
        raise NotImplementedError("Subclasses must implement predict()")
        
    @property
    def unwrapped(self):
        """Returns the unwrapped agent without any wrappers.
        
        Returns:
            Callable: The underlying agent without any wrappers.
        """
        return self.agent

class CentralMaWrapper(BaseWrapper):
    """
    Wraps a GLOSA agent to function as a centralized multi-agent controller.
    """
    def __init__(self, agent: Callable):
        super().__init__(agent)

    def predict(self, observation: gym.spaces.Dict, **kwargs):
        """Predict actions for all agents in the centralized multi-agent environment.
        
        This method takes a state dictionary containing information about all agents
        and returns a list of actions, one for each agent. It handles the conversion
        between centralized and individual agent states.

        Args:
            state (gym.spaces.Dict): Dictionary containing the current state of all agents,
                                   including a list of agent IDs under the 'id' key.
            **kwargs: Additional keyword arguments passed to the underlying agent's predict method.

        Returns:
            list: List of actions, one for each agent in the environment.
        """
        # Extract list of agent IDs from the state
        current_agent_ids = observation['id']
        current_id_mapping = observation['id_mapping']
        actions = [0 for _ in range(len(current_id_mapping))]

        # Get the indices where current_id_mapping is 1
        if isinstance(current_id_mapping, torch.Tensor):
            active_indices = [i for i, val in enumerate(current_id_mapping.squeeze().tolist()) if val == 1]
        else:
            active_indices = [i for i, val in enumerate(current_id_mapping) if val == 1]
        assert len(active_indices) == len(current_agent_ids)
        
        # Generate action for each agent and adds it to the actions list
        for agent_id, active_index in zip(current_agent_ids, active_indices):
            # Create individual agent state and predict action
            agent_state = {'id': agent_id}
            action, _ = self.agent.predict(observation=agent_state)
            actions[active_index] = action
        
        # convert to numpy array
        actions = np.array(actions)
            
        return actions, {'agent_ids': current_agent_ids}

class DecentralizedWrapper(BaseWrapper):
    """
    Wraps a GLOSA agent to function as a decentralized multi-agent controller.
    """
    def __init__(self, agent: Callable):
        super().__init__(agent)

    def predict(self, observation: gym.spaces.Dict, **kwargs):
        """Predict actions for all agents in the decentralized multi-agent environment.
        
        This method takes a state dictionary containing information about all agents
        and returns a list of actions, one for each agent. It handles the conversion
        between decentralized and individual agent states.
        """
        features = list(observation.keys())
        seperated_observations = []
        for i in range(len(observation[features[0]])):
            agent_observation = {feature: observation[feature][i] for feature in features}
            seperated_observations.append(agent_observation)
        actions = []
        predicted_phases_infos = []
        for seperated_observation in seperated_observations:
            if 'id' in seperated_observation and 'id' not in self.agent.observation_space.keys():
                del seperated_observation['id']
            action, predicted_phases_info = self.agent.predict(observation=seperated_observation)
            if predicted_phases_info is None:
                predicted_phases_info = seperated_observation['phase_sequence']
            actions.append(action)
            predicted_phases_infos.append(predicted_phases_info)
        return actions, predicted_phases_infos
        

