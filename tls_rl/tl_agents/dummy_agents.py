"""
This is a dummy agent that always sets the speed to the maximum speed
"""
import gymnasium as gym
import configparser

class DummyAgent:
    def __init__(self, config: configparser.ConfigParser, env: gym.Env):
        self.config = config
        self.env = env
        self.action_space = env.action_space

    def predict(self, obs: gym.spaces.Dict, deterministic: bool = True) -> float:
        return self.action_space.sample()