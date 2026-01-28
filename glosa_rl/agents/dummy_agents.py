"""
This is a dummy agent that always sets the speed to the maximum speed
"""
import gymnasium as gym
import configparser
import random

class NormalAgent:
    """
    Dummy agent that always sets the speed to the maximum speed
    """
    def __init__(self, config: configparser.ConfigParser):
        self.config = config

        self.observation_space = dict({
            'id': str
        })

    def predict(self, observation: gym.spaces.Dict, deterministic: bool = True) -> float:
        if 'id' not in observation:
            return 1.0, {}
        if isinstance(observation['id'], list):
            result, info = self.batch_predict(observation)
            return result, info
        else:
            result, info = self._predict_single(observation)
            return result, info

    def batch_predict(self, observation: gym.spaces.Dict):
        full_results = []
        full_info = []
        actions = [1.0 for _ in range(len(observation[list(observation.keys())[0]]))]
        return actions, {}
    
    def _predict_single(self, observation: gym.spaces.Dict):
        return 1.0, {}

class DummyAgent:
    """
    Dummy agent that always sets the speed to a random speed between 0 and 1
    """
    def __init__(self, config: configparser.ConfigParser):
        self.config = config

    def predict(self, obs: gym.spaces.Dict, deterministic: bool = True) -> float:
        return random.uniform(0, 1), {}