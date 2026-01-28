import numpy as np
from gymnasium.spaces import Box, Dict
from stable_baselines3.common.vec_env import VecEnvWrapper

class VecDictFrameStack(VecEnvWrapper):
    """
    VecFrameStack that either:
      • stacks the whole Box (if obs_space is Box and stack_key=="box"), or
      • stacks only a specified key in a Dict obs_space.
    """
    def __init__(self, venv, n_stack: int, stack_key: str = "box", flatten: bool = True):
        super().__init__(venv)
        self.n_stack = n_stack
        self.stack_key = stack_key
        self.flatten = flatten
        obs_space = venv.observation_space

        # CASE 1: Box + stack_key=="box" → stack entire observation
        if isinstance(obs_space, Box) and stack_key == "box":
            low  = np.repeat(obs_space.low[np.newaxis], n_stack, axis=0)
            high = np.repeat(obs_space.high[np.newaxis], n_stack, axis=0)
            if flatten:
                low = low.flatten()
                high = high.flatten()
            self.observation_space = Box(low=low, high=high, dtype=obs_space.dtype)
            self._box_mode = True
            # buffer shape: (num_envs, n_stack, *obs_shape)
            self.stacked = np.zeros((venv.num_envs, n_stack) + obs_space.shape,
                                    dtype=obs_space.dtype)
            return

        # CASE 2: Dict → must contain stack_key
        assert isinstance(obs_space, Dict), "For stack_key != 'box', obs_space must be Dict"
        assert stack_key in obs_space.spaces, f"Key '{stack_key}' not in observation_space"

        box_sub = obs_space.spaces[stack_key]
        assert isinstance(box_sub, Box), f"Space for key '{stack_key}' must be Box"

        # build new Dict: only stack the chosen key
        new_spaces = dict(obs_space.spaces)
        low  = np.repeat(box_sub.low[np.newaxis], n_stack, axis=0)
        high = np.repeat(box_sub.high[np.newaxis], n_stack, axis=0)
        if flatten:
            low = low.flatten()
            high = high.flatten()
        new_spaces[stack_key] = Box(low=low, high=high, dtype=box_sub.dtype)
        self.observation_space = Dict(new_spaces)

        self._box_mode = False
        # buffer: (num_envs, n_stack, *sub_shape)
        self.stacked = np.zeros((venv.num_envs, n_stack) + box_sub.shape,
                                dtype=box_sub.dtype)

    def reset(self):
        obs = self.venv.reset()

        if self._box_mode:
            # fill buffer with first frame
            first = obs
            self.stacked[:] = np.repeat(first[:, None], self.n_stack, axis=1)
            if self.flatten:
                stacked_flat = self.stacked.copy()
                stacked_flat = stacked_flat.reshape(stacked_flat.shape[0], -1)
                return stacked_flat
            return self.stacked.copy()

        # dict mode
        first = obs[self.stack_key]
        self.stacked[:] = np.repeat(first[:, None], self.n_stack, axis=1)
        obs[self.stack_key] = self.stacked.copy()
        if self.flatten:    
            stacked_flat = self.stacked.copy()
            stacked_flat = stacked_flat.reshape(stacked_flat.shape[0], -1)
            obs[self.stack_key] = stacked_flat # flatten the observation to a single vector
        return obs

    def step_async(self, actions):
        self.venv.step_async(actions)

    def step_wait(self):
        obs, rewards, dones, infos = self.venv.step_wait()

        # extract the new frame(s)
        if self._box_mode:
            new_frames = obs
        else:
            new_frames = obs[self.stack_key]

        # roll, zero on done, append
        self.stacked = np.roll(self.stacked, -1, axis=1)
        for i, done_i in enumerate(dones):
            if done_i:
                self.stacked[i] = 0
        self.stacked[:, -1] = new_frames

        # build output
        if self._box_mode:
            out = self.stacked
        else:
            obs[self.stack_key] = self.stacked
            out = obs

        # flatten if needed
        if self.flatten:
            if self._box_mode:  
                obs = out.reshape((out.shape[0], -1))
            else:
                obs[self.stack_key] = out[self.stack_key].reshape((out[self.stack_key].shape[0], -1))
            # handle terminal_observation flattening...
            for i, info in enumerate(infos):
                if 'terminal_observation' in info:
                    info['terminal_observation'] = obs
            return obs, rewards, dones, infos

        return out, rewards, dones, infos
