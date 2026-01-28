"""
This paper investigates the claim that agents that are easier to forecast try to find areas in the 
observation space that are easier to predict.
"""

import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional
import sys
import h5py
import json
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analysis.lipschitz import load_transitions
from sap.train import test_predictor
from wmu.feature_hooks import reconstruct_layer_features
from typing import List
from common.utils import resolve_group_name_dirs

def sample_observations(obs: np.ndarray, num_samples: int):
    idx = np.random.choice(obs.shape[0], size=num_samples, replace=False)
    return obs[idx]

def find_closest_observations(obs, base_obs):
    diff = np.sum((obs - base_obs) ** 2, axis=1)
    idx = np.argmin(diff)
    diff = diff[idx]
    return idx, diff

def run_analysis(FoRL_dir: str, ppo_dir: str, num_samples: int, SAP: str = "horizon$_seq1_usesimFalse_MLP", forecasting_horizon: List[int] = [1, 4, 9]):
    print(f"Running state preference analysis for FoRL dir: {FoRL_dir}")

    full_accs = {}
    for h in forecasting_horizon:
        forl_obs, forl_actions, forl_episodes, forl_meta_obs = load_transitions(os.path.join(FoRL_dir, "transition_recording", "dataset_training.h5"))
        obs_samples = sample_observations(forl_obs, num_samples)
        base_SAP_dir = os.path.join(ppo_dir, 'sap', SAP.replace("$", str(h)))
        base_obs, base_actions, base_episodes, base_meta_obs = load_transitions(os.path.join(ppo_dir, "transition_recording", "dataset_testing.h5"))
        if obs_samples.shape[1] > base_obs.shape[1]:
            obs_samples = obs_samples[:, :base_obs.shape[1]]
        if base_obs.shape[1] > obs_samples.shape[1]:
            base_obs = base_obs[:, :obs_samples.shape[1]]
        
        closest_obs_idxs = []
        closest_diffs = []
        for o in obs_samples:
            closest_obs_idx, closest_diff = find_closest_observations(o, base_obs)
            closest_obs_idxs.append(closest_obs_idx)
            closest_diffs.append(closest_diff)
        
        # run the SAP model on the sampled dataset
        config = json.load(open(os.path.join(base_SAP_dir, "config.json")))
        full_acc =test_predictor(os.path.join(base_SAP_dir, "predictor_best.ckpt"), os.path.join(os.path.dirname(os.path.dirname(base_SAP_dir)), "transition_recording", "dataset_testing.h5"), config, idx_to_use=closest_obs_idxs)
        full_accs[h] = full_acc
        print(f"Full acc for horizon {h}: {full_acc}")
    
    with open(os.path.join(FoRL_dir, "state_preference.json"), "w") as f:
        json.dump(full_accs, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", type=str, required=False, default=None)
    parser.add_argument("--group_name", type=str, required=False, default=None)
    parser.add_argument("--PPO_dir", type=str, required=False, default=None)
    parser.add_argument("--base_path", type=str, required=False, default=None)
    parser.add_argument("--num_samples", type=int, default=5000)
    args = parser.parse_args()

    dirs = resolve_group_name_dirs(args)

    for dir in tqdm(dirs, desc="Running state preference analysis"):
        run_analysis(dir, ppo_dir=args.PPO_dir, num_samples=args.num_samples)
    