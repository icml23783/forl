import gymnasium as gym
import numpy as np
from typing import Tuple
from typing import Dict as DictType

class ActionProlongingWrapper(gym.Wrapper):
    """
    A wrapper that adapts the environment to use action prolonging.
    I.e. the action is not executed for a single time step, but for a sequence of time steps.

    """
    def __init__(self, env: gym.Env, prolong_length: int):
        super().__init__(env)
        self.prolong_length = prolong_length # the number of time steps to prolong the action for

    def step(self, action):
        total_reward = 0.0
        for i in range(self.prolong_length):
            next_state, reward, terminated, truncated, info = self.env.step(action)
            total_reward += reward
            if (terminated or truncated):
                break

        return next_state, total_reward, terminated, truncated, info

    def reset(self, **kwargs):
        return self.env.reset(**kwargs)