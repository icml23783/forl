import random
import os
import json
import numpy as np
import torch
import gymnasium as gym
import highway_env
from typing import Optional, List
import argparse
import sys
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tls_rl"))
from tls_rl.env_generator import TlsEnvGenerator
from gymnasium.wrappers import RecordVideo

environments = {
    "CartPole-v1": gym.make("CartPole-v1"),
    "LunarLander-v2": gym.make("LunarLander-v3"),
    "highway-v0": gym.make("highway-fast-v0", render_mode=None),
}

class FlattenObservation(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        self.observation_space = gym.spaces.Box(low=0, high=1, shape=(self.observation_space.shape[0] * self.observation_space.shape[1],))
    
    def observation(self, observation):
        return observation.flatten()

def set_global_seed(seed: int):
    """Seed Python, NumPy, PyTorch (CPU & GPU)."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def init_tls_generator(base_path: str = "generated_environment"):
    tls_env_generator = TlsEnvGenerator(base_path=base_path, flatten_observations=True)
    return tls_env_generator


def make_env(rank, env_id, seed, tls_env_generator: Optional[TlsEnvGenerator] = None, manipulate_state_fraction: float = 0.0):
    def _init():
        if env_id == "tls":
            assert tls_env_generator is not None, "TLS environment generator not initialized"
            env = tls_env_generator._create_env(rank)
        else:
            env = create_environment(env_id, manipulate_state_fraction=manipulate_state_fraction)
            env.reset(seed=seed + rank)
            env.action_space.seed(seed + rank)
            env.observation_space.seed(seed + rank)
        return env
    return _init

def create_environment(env_id: str, record_video: bool = False, save_dir: str = "videos", manipulate_state_fraction: float = 0.0):
    render_mode = "rgb_array" if record_video else None
    if env_id == "tls":
        env = TlsEnvGenerator(base_path="generated_environment", flatten_observations=True, manipulate_state_fraction=manipulate_state_fraction)._create_env(rank=0)
    elif "highway" in env_id:
        env = gym.make(env_id, render_mode=render_mode, config={
                           "action": {"type": "ContinuousAction"},
                       })
        env.unwrapped.configure({
            "vehicles_count": 8,
            "duration": 40,
            "observation": {"type": "Kinematics"},
            "action": {"type": "ContinuousAction"}
        })
        env = FlattenObservation(env)
    else:
        env = gym.make(env_id, render_mode=render_mode)
    if record_video:
        env = RecordVideo(env, video_folder=save_dir, episode_trigger=lambda episode_id: True)
    return env

def flatten_dict(d, parent_key='', sep='/'):
    items = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(flatten_dict(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)

def resolve_group_name_dirs(args: argparse.Namespace) -> List[str]:
    # Ensure that exactly one of dataset_dir, group_name, or base_path is set (not None)
    set_args = [args.dataset_dir is not None, args.group_name is not None, args.base_path is not None]
    assert sum(set_args) == 1, "Exactly one of --dataset_dir, --group_name, or --base_path must be set."

    if args.group_name is not None:
        dataset_dirs = []
        group_name = args.group_name.split("/")[-1]
        base_path = args.group_name.split(group_name)[0][:-1]
        # iterate throug the files in the base_path and find the one that contains the group_name in the config.json
        for run in os.listdir(base_path):
            for file in os.listdir(os.path.join(base_path, run)):
                if file == "config.json":
                    with open(os.path.join(base_path, run, file), "r") as f:
                        config = json.load(f)
                        if "group_name" in config.keys():
                            if config["group_name"] == group_name:
                                dataset_dirs.append(os.path.join(base_path, run))
        assert len(dataset_dirs) > 0, f"No dataset directories found for group_name {group_name}"
    elif args.base_path is not None:
        dir = os.listdir(args.base_path)
        dataset_dirs = [os.path.join(args.base_path, d) for d in dir]
        # remove the groupname dir
        if "groupname_results" in dataset_dirs:
            dataset_dirs.remove("groupname_results")
    else:
        dataset_dirs = [args.dataset_dir]
    return dataset_dirs

if __name__ == "__main__":
    env = create_environment("highway-fast-v0")
    env.reset()
    for i in range(100):
        action = env.action_space.sample()
        env.step(action)
    env.close()