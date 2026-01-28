import gymnasium as gym
import numpy as np
from typing import Tuple
from typing import Dict as DictType

class ActionChunkingWrapper(gym.Wrapper):
    """
    A wrapper that adapts teh environment to use action chunking. I.e the action does not only predict the next action, the a set of L actions that are predicted.
    Other than the the FoRL wrapper, the additonal actions are directly set within the environment. I.e. it is an open loop approach. similar to the work presented in: 
    https://arxiv.org/abs/2507.07969
    """
    def __init__(self, env: gym.Env, chunk_size: int):
        super().__init__(env)
        self.chunk_size = chunk_size # the number of actions to predict. In the FoRl convention, this is L

        self.action_space, self.original_action_space = self._adapt_action_space(env.action_space)

    def step(self, action):
        total_reward = 0.0
        for i in range(self.chunk_size):
            next_state, reward, terminated, truncated, info = self.env.step(action[i])
            total_reward += reward
            if (terminated or truncated):
                break

        return next_state, total_reward, terminated, truncated, info

    def reset(self, **kwargs):
        return self.env.reset(**kwargs)
    
    def _adapt_action_space(self, action_space: gym.Space) -> Tuple[gym.Space, gym.Space]:
        """
        Adapt the action space to accommodate action chunking.
        
        For discrete action spaces, returns a MultiDiscrete space with n dimensions,
        where n is the chunk size. Each dimension has the same number of 
        possible actions as the original space.
        
        For continuous (Box) action spaces, returns a Box space with dimensions
        expanded by the chunk size, maintaining the original bounds.
        
        Args:
            action_space (gym.Space): Original action space from the environment (can be discrete or continuous)
            
        Returns:
            tuple: (adapted_space, original_space) where adapted_space is the new
                  action space and original_space is unchanged
        
        Raises:
            ValueError: If the action space type is not supported
        """
        if isinstance(action_space, gym.spaces.Discrete):
            return gym.spaces.MultiDiscrete([action_space.n] * self.chunk_size), action_space

        elif isinstance(action_space, gym.spaces.Box):
            return gym.spaces.Box(
                low=np.tile(action_space.low, self.chunk_size),
                high=np.tile(action_space.high, self.chunk_size),
                dtype=action_space.dtype
            ), action_space

        else:
            raise ValueError(f"Unsupported action space type: {type(action_space)}")