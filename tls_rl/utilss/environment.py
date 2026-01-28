import shutil
import os
import configparser
from typing import Dict
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.vec_env import VecMonitor
from typing import Callable, List, Optional, Any
from stable_baselines3.common.vec_env.base_vec_env import VecEnv
from utilss.utils_ import unwrap_env, convert_to_interpreted_dict    
import sys
import numpy as np

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tls_rl.utilss.evaluation import Evaluator


def create_environment(
    config: configparser.ConfigParser,
    traffic_light: Dict[str, Dict[str, int]],
    sumo_path: str,
    experiment_name: str,
    env_class: Callable,
    benchmark_reward: Optional[Dict[str, float]] = None, 
    create_predictions: bool = False, 
    debug = False
    ) -> VecEnv:

    if debug:
        env_num = 0
        env = make_env(
            env_num,
            config,
            traffic_light,
            sumo_path,
            env_class,
            experiment_name,
            benchmark_reward=benchmark_reward,
            create_predictions=create_predictions
        )()
        return env

    envs = [
        make_env(
            env_num,
            config,
            traffic_light,
            sumo_path,
            env_class,
            experiment_name,
            benchmark_reward=benchmark_reward,
            create_predictions=create_predictions
        )
        for env_num in range(config.getint('RL-Training', 'num_envs'))
    ]
    env = SubprocVecEnv(envs)
    env = VecMonitor(env, os.path.join(os.path.dirname(sumo_path), experiment_name))
    return env

def create_recording_env(
    process_num: int,
    config: configparser.ConfigParser,
    traffic_light: Dict[str, Dict[str, int]],
    sumo_path: str,
    experiment_name: str,
    env_class: Callable,
    evaluator: Optional["Evaluator"] = None,
    benchmark_reward: Optional[Dict[str, float]] = None,
    path_prefix: str = 'runs',
    create_predictions: bool = False
    ) -> VecEnv:
    observation_type = config.get('RL-Training', 'observation_type')
    envs = [
        make_env(
            process_num,
            config,
            traffic_light,
            sumo_path,
            env_class,
            experiment_name,
            evaluator,
            benchmark_reward,
            path_prefix=path_prefix, 
            create_predictions=create_predictions
        )
    ]
    env = EvaluationDummyVecEnv(envs)
    env = EvaluationVecMonitor(env, os.path.join(os.path.dirname(sumo_path), experiment_name))
    return env

def make_env(
    rank: int,
    config: configparser.ConfigParser,
    traffic_light: Dict[str, Dict[str, int]],
    sumo_path: str,
    env_class: Callable[..., VecEnv],
    experiment_name: str,
    evaluator: Optional["Evaluator"] = None,
    benchmark_reward: Optional[Dict[str, float]] = None,
    path_prefix: str = 'runs',
    create_predictions: bool = False
    ) -> Callable[[], VecEnv]:

    def _init() -> VecEnv:
        sumo_path_rank = f'{sumo_path}_{rank}'
        os.makedirs(sumo_path_rank, exist_ok=True)
        for filename in os.listdir(sumo_path):
            if not filename.startswith('.'):
                src_file = os.path.join(sumo_path, filename)
                dst_file = os.path.join(sumo_path_rank, filename)
                shutil.copy(src_file, dst_file)
        env = env_class(
            config,
            traffic_light,
            sumo_path_rank,
            env_num=rank,
            evaluator=evaluator,
            benchmark_reward=benchmark_reward,
            path_prefix=path_prefix
        )
        
        if create_predictions:
            env = PredictionWrapper(env, convert_to_interpreted_dict(config._sections['prediction']))
        return env
    return _init

class EvaluationDummyVecEnv(DummyVecEnv):
    def reset(self, **kwargs):
        for env_idx in range(self.num_envs):
            maybe_options = {"options": self._options[env_idx]} if self._options[env_idx] else {}
            maybe_options.update(kwargs)
            obs, self.reset_infos[env_idx] = self.envs[env_idx].reset(seed=self._seeds[env_idx], **maybe_options)
            self._save_obs(env_idx, obs)
        # Seeds and options are only used once
        self._reset_seeds()
        self._reset_options()
        return self._obs_from_buf()

class EvaluationVecMonitor(VecMonitor):
    def reset(self, **kwargs):
        obs = self.venv.reset(**kwargs)
        self.episode_returns = np.zeros(self.num_envs, dtype=np.float32)
        self.episode_lengths = np.zeros(self.num_envs, dtype=np.int32)
        return obs