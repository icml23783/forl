import inspect
import pickle
from copy import deepcopy
from typing import Any, Dict, List, Optional, Union

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from stable_baselines3.common import utils
from stable_baselines3.common.running_mean_std import RunningMeanStd
from stable_baselines3.common.vec_env import VecEnv, VecEnvWrapper
from stable_baselines3.common.vec_env.base_vec_env import VecEnvStepReturn
from stable_baselines3.common.preprocessing import is_image_space


class CustomVecNormalize(VecEnvWrapper):
    """
    VecNormalize variant that supports Dict observation spaces and allows
    normalizing only a subset of dict keys.

    For non-dict observations, behavior is identical to standard VecNormalize.

    :param venv:        Vectorized environment to wrap.
    :param training:    Whether to update running statistics (obs/reward).
    :param norm_obs:    Whether to normalize observations.
    :param norm_reward: Whether to normalize rewards.
    :param clip_obs:    Max absolute value for normalized observations.
    :param clip_reward: Max absolute value for normalized discounted reward.
    :param gamma:       Discount factor for reward normalization.
    :param epsilon:     Small value to avoid division by zero.
    :param norm_obs_keys:
        Only for Dict observations:
        List of keys to normalize. Keys must be Box spaces.
        If None and obs is Dict, all Box-typed keys are normalized.
    """

    obs_spaces: Dict[str, spaces.Space]
    old_obs: Union[np.ndarray, Dict[str, np.ndarray]]

    def __init__(
        self,
        venv: VecEnv,
        training: bool = True,
        norm_obs: bool = True,
        norm_reward: bool = True,
        clip_obs: float = 10.0,
        clip_reward: float = 10.0,
        gamma: float = 0.99,
        epsilon: float = 1e-8,
        norm_obs_keys: Optional[List[str]] = None,
    ):
        super().__init__(venv)

        self.training = training
        self.norm_obs = norm_obs
        self.norm_reward = norm_reward
        self.clip_obs = clip_obs
        self.clip_reward = clip_reward
        self.gamma = gamma
        self.epsilon = epsilon
        self.norm_obs_keys = norm_obs_keys

        # For pickling support
        self.class_attributes = dict(inspect.getmembers(self.__class__))

        # === Observation RMS setup ===
        if self.norm_obs:
            self._sanity_checks()

            if isinstance(self.observation_space, spaces.Dict):
                # Dict obs: build RunningMeanStd only for selected keys
                self.obs_spaces = self.observation_space.spaces

                # by now self.norm_obs_keys is guaranteed set & valid
                assert self.norm_obs_keys is not None
                self.obs_rms: Dict[str, RunningMeanStd] = {
                    key: RunningMeanStd(shape=self.obs_spaces[key].shape)
                    for key in self.norm_obs_keys
                }

                # Update obs space bounds for image-like keys we normalize
                for key in self.norm_obs_keys:
                    if is_image_space(self.obs_spaces[key]):
                        self.observation_space.spaces[key] = spaces.Box(
                            low=-clip_obs,
                            high=clip_obs,
                            shape=self.obs_spaces[key].shape,
                            dtype=np.float32,
                        )

            else:
                # Standard Box obs
                self.obs_rms = RunningMeanStd(shape=self.observation_space.shape)  # type: ignore[arg-type]

                # Same image handling as SB3 VecNormalize
                if is_image_space(self.observation_space):
                    self.observation_space = spaces.Box(
                        low=-clip_obs,
                        high=clip_obs,
                        shape=self.observation_space.shape,
                        dtype=np.float32,
                    )

        else:
            # Still define for type consistency
            self.obs_rms = None  # type: ignore[assignment]

        # === Reward RMS setup ===
        self.ret_rms = RunningMeanStd(shape=())
        self.returns = np.zeros(self.num_envs, dtype=np.float64)

        # Buffers for "original" values
        self.old_obs = None  # type: ignore[assignment]
        self.old_reward = np.array([], dtype=np.float32)

    # ----------------------------------------------------------------------- #
    # Sanity checks
    # ----------------------------------------------------------------------- #
    def _sanity_checks(self) -> None:
        """
        Validate observation spaces for normalization.
        Ensures that keys in norm_obs_keys are Box spaces.
        """
        obs_space = self.observation_space

        if isinstance(obs_space, spaces.Dict):
            # If no keys specified, normalize all Box keys by default
            if self.norm_obs_keys is None:
                self.norm_obs_keys = [
                    k for k, space in obs_space.spaces.items()
                    if isinstance(space, spaces.Box)
                ]

            # Validate keys
            for key in self.norm_obs_keys:
                if key not in obs_space.spaces:
                    raise KeyError(
                        f"Key '{key}' not found in Dict observation space. "
                        f"Available keys: {list(obs_space.spaces.keys())}"
                    )
                if not isinstance(obs_space.spaces[key], spaces.Box):
                    raise ValueError(
                        f"CustomVecNormalize only supports Box spaces for normalization, "
                        f"but key '{key}' is {type(obs_space.spaces[key])}."
                    )

        elif isinstance(obs_space, spaces.Box):
            if self.norm_obs_keys is not None:
                raise ValueError(
                    "`norm_obs_keys` is only valid for Dict observation spaces."
                )

        else:
            raise ValueError(
                "CustomVecNormalize only supports Box and Dict observation spaces, "
                f"got: {type(obs_space)}"
            )

    # ----------------------------------------------------------------------- #
    # Pickling support
    # ----------------------------------------------------------------------- #
    def __getstate__(self) -> Dict[str, Any]:
        """
        Gets state for pickling.
        Excludes VecEnv and derived attributes.
        """
        state = self.__dict__.copy()
        # not pickleable
        state.pop("venv", None)
        state.pop("class_attributes", None)
        # derived
        state.pop("returns", None)
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        """
        Restores pickled state.
        User must call set_venv() after unpickling.
        """
        # Backward compatibility: set norm_obs_keys if missing for Dict
        if "norm_obs_keys" not in state and isinstance(state.get("observation_space"), spaces.Dict):
            dict_space = state["observation_space"]
            state["norm_obs_keys"] = [
                k for k, space in dict_space.spaces.items()
                if isinstance(space, spaces.Box)
            ]

        self.__dict__.update(state)
        self.venv = None  # will be set by set_venv()
        self.class_attributes = dict(inspect.getmembers(self.__class__))

    def set_venv(self, venv: VecEnv) -> None:
        """
        Attach the underlying VecEnv after loading.
        """
        if self.venv is not None:
            raise ValueError("Trying to set venv of an already initialized CustomVecNormalize.")

        self.venv = venv
        self.num_envs = venv.num_envs
        self.render_mode = venv.render_mode
        self.class_attributes = dict(inspect.getmembers(self.__class__))

        # Ensure observation_spaces align
        utils.check_shape_equal(self.observation_space, venv.observation_space)
        self.returns = np.zeros(self.num_envs, dtype=np.float64)

    # ----------------------------------------------------------------------- #
    # Core VecEnv API
    # ----------------------------------------------------------------------- #
    def step_wait(self) -> VecEnvStepReturn:
        obs, rewards, dones, infos = self.venv.step_wait()
        assert isinstance(obs, (np.ndarray, dict))

        self.old_obs = obs
        self.old_reward = rewards.copy()

        # Update obs stats
        if self.training and self.norm_obs and self.obs_rms is not None:
            if isinstance(obs, dict) and isinstance(self.obs_rms, dict):
                for key, rms in self.obs_rms.items():
                    rms.update(obs[key])
            elif isinstance(self.obs_rms, RunningMeanStd):
                self.obs_rms.update(obs)

        # Normalize obs
        obs = self.normalize_obs(obs)

        # Update & normalize rewards
        if self.training:
            self._update_reward(rewards)
        rewards = self.normalize_reward(rewards)

        # Normalize terminal_observation in infos
        for i, done in enumerate(dones):
            if done and "terminal_observation" in infos[i]:
                infos[i]["terminal_observation"] = self.normalize_obs(
                    infos[i]["terminal_observation"]
                )

        self.returns[dones] = 0.0
        return obs, rewards, dones, infos

    def reset(self) -> Union[np.ndarray, Dict[str, np.ndarray]]:
        obs = self.venv.reset()
        assert isinstance(obs, (np.ndarray, dict))

        self.old_obs = obs
        self.returns = np.zeros(self.num_envs, dtype=np.float64)

        if self.training and self.norm_obs and self.obs_rms is not None:
            if isinstance(obs, dict) and isinstance(self.obs_rms, dict):
                for key, rms in self.obs_rms.items():
                    rms.update(obs[key])
            elif isinstance(self.obs_rms, RunningMeanStd):
                self.obs_rms.update(obs)

        return self.normalize_obs(obs)

    # ----------------------------------------------------------------------- #
    # Normalization helpers
    # ----------------------------------------------------------------------- #
    def _update_reward(self, reward: np.ndarray) -> None:
        self.returns = self.returns * self.gamma + reward
        self.ret_rms.update(self.returns)

    def _normalize_obs_array(self, obs: np.ndarray, rms: RunningMeanStd) -> np.ndarray:
        return np.clip(
            (obs - rms.mean) / np.sqrt(rms.var + self.epsilon),
            -self.clip_obs,
            self.clip_obs,
        )

    def _unnormalize_obs_array(self, obs: np.ndarray, rms: RunningMeanStd) -> np.ndarray:
        return obs * np.sqrt(rms.var + self.epsilon) + rms.mean

    def normalize_obs(
        self, obs: Union[np.ndarray, Dict[str, np.ndarray]]
    ) -> Union[np.ndarray, Dict[str, np.ndarray]]:
        obs_ = deepcopy(obs)

        if not self.norm_obs or self.obs_rms is None:
            return obs_

        if isinstance(obs_, dict) and isinstance(self.obs_rms, dict):
            # Only normalize selected keys
            for key, rms in self.obs_rms.items():
                obs_[key] = self._normalize_obs_array(obs_[key], rms).astype(np.float32)
        else:
            # Box obs
            assert isinstance(self.obs_rms, RunningMeanStd)
            obs_ = self._normalize_obs_array(obs_, self.obs_rms).astype(np.float32)

        return obs_

    def normalize_reward(self, reward: np.ndarray) -> np.ndarray:
        if self.norm_reward:
            reward = np.clip(
                reward / np.sqrt(self.ret_rms.var + self.epsilon),
                -self.clip_reward,
                self.clip_reward,
            )
        return reward.astype(np.float32)

    def unnormalize_obs(
        self, obs: Union[np.ndarray, Dict[str, np.ndarray]]
    ) -> Union[np.ndarray, Dict[str, np.ndarray]]:
        obs_ = deepcopy(obs)

        if not self.norm_obs or self.obs_rms is None:
            return obs_

        if isinstance(obs_, dict) and isinstance(self.obs_rms, dict):
            for key, rms in self.obs_rms.items():
                obs_[key] = self._unnormalize_obs_array(obs_[key], rms)
        else:
            assert isinstance(self.obs_rms, RunningMeanStd)
            obs_ = self._unnormalize_obs_array(obs_, self.obs_rms)

        return obs_

    def unnormalize_reward(self, reward: np.ndarray) -> np.ndarray:
        if self.norm_reward:
            return reward * np.sqrt(self.ret_rms.var + self.epsilon)
        return reward

    # ----------------------------------------------------------------------- #
    # Access to original (unnormalized) values
    # ----------------------------------------------------------------------- #
    def get_original_obs(self) -> Union[np.ndarray, Dict[str, np.ndarray]]:
        return deepcopy(self.old_obs)

    def get_original_reward(self) -> np.ndarray:
        return self.old_reward.copy()

    # ----------------------------------------------------------------------- #
    # Save / Load
    # ----------------------------------------------------------------------- #
    @staticmethod
    def load(load_path: str, venv: VecEnv) -> "CustomVecNormalize":
        with open(load_path, "rb") as f:
            vec_norm = pickle.load(f)
        assert isinstance(vec_norm, CustomVecNormalize)
        vec_norm.set_venv(venv)
        return vec_norm

    def save(self, save_path: str) -> None:
        with open(save_path, "wb") as f:
            pickle.dump(self, f)
