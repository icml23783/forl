import argparse, json, os, math
import numpy as np
import torch as th
import h5py
import gymnasium as gym
import matplotlib.pyplot as plt
import sys
from itertools import groupby
from tqdm import tqdm
from typing import Optional

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analysis_helpers import load_transitions
from stable_baselines3 import PPO, A2C
from common.utils import create_environment
from common.helpers import reconstruct_from_meta  # keep this to support dict obs
from common.utils import resolve_group_name_dirs
from compression import run_compression


def load_model(agent_path):
    for Algo in (PPO, A2C):
        try:
            m = Algo.load(agent_path)
            return m, Algo.__name__
        except Exception:
            pass
    raise RuntimeError("Failed to load agent with PPO/A2C.")


def box_norm_stats(space: gym.spaces.Box):
    low, high = np.array(space.low, dtype=np.float32), np.array(space.high, dtype=np.float32)
    scale = high - low
    scale[~np.isfinite(scale)] = 2.0
    offset = (high + low) / 2.0
    offset[~np.isfinite(offset)] = 0.0
    scale2 = np.where(scale == 0, 1.0, scale / 2.0)  # map roughly to [-1, 1]
    return offset, scale2

def random_unit_vectors(shape, n, rng):
    """
    Generate n random unit vectors of shape shape.
    """
    v = rng.normal(size=(n,) + shape).astype(np.float32)
    v = v / np.maximum(1e-12, np.linalg.norm(v.reshape(n, -1), axis=1, keepdims=True))
    return v

def action_distribution_discrete(n_actions, actions):
    counts = np.bincount(actions.squeeze(), minlength=n_actions)
    total = counts.sum()
    return (counts / total).tolist() if total > 0 else (counts * 0).tolist()

def mean_action_length(actions):
    actions = actions.squeeze().tolist()
    return np.mean([len(list(group)) for _, group in groupby(actions)])
    

def save_histograms_grid(data_T: np.ndarray, outpath: str, obs_space: gym.spaces.Box, n_bins: int = 50):
    """data_T: shape (obs_dim, N)  — one histogram per dimension."""
    n_vars = data_T.shape[0]
    cols = int(math.ceil(math.sqrt(n_vars)))
    rows = int(math.ceil(n_vars / cols))
    min_x = np.array(obs_space.low).ravel()
    max_x = np.array(obs_space.high).ravel()

    fig, axes = plt.subplots(rows, cols, figsize=(3*cols, 3*rows))
    axes = np.atleast_1d(axes).ravel()
    for i in range(n_vars):
        lo = float(min_x[i]) if np.isfinite(min_x[i]) else float(np.min(data_T[i]))
        hi = float(max_x[i]) if np.isfinite(max_x[i]) else float(np.max(data_T[i]))
        axes[i].hist(data_T[i], bins=n_bins, edgecolor="black", range=(lo, hi))
        axes[i].set_title(f"obs[{i}]")
    for j in range(n_vars, len(axes)):
        axes[j].axis("off")
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()


@th.no_grad()
def model_outputs(model, obs_np: np.ndarray, meta_obs: Optional[dict], use_logits: bool, s_additional: np.ndarray = None):
    """Return (out, entropy). out is probs (default) or logits/Q depending on flags/model."""
    device = model.device
    obs_t = th.as_tensor(obs_np, dtype=th.float32, device=device)
    if s_additional is not None:
        s_additional_t = th.as_tensor(s_additional, dtype=th.float32, device=device).unsqueeze(0).repeat(obs_t.shape[0], 1)
        obs_t = th.cat([obs_t, s_additional_t], dim=1)
    obs_recon = reconstruct_from_meta(obs_t, meta_obs) if meta_obs is not None else obs_t

    dist = model.policy.get_distribution(obs_recon)    # CategoricalDistribution
    try: 
        cat = dist.distribution[0]                            # torch.distributions.Categorical
    except:
        cat = dist.distribution
    out = cat.logits if use_logits else cat.probs
    # dist.entropy() is (N,) for categorical
    entropy = dist.entropy()

    return out.detach().cpu().numpy(), (None if entropy is None else entropy.mean().item())


def lipschitz_and_agreement(model, env, obs_np: np.ndarray, meta_obs: Optional[dict],
                            radius: float, n_dirs: int, use_logits: bool,
                            seed: int = 0, clip_to_space: bool = True):
    assert isinstance(env.observation_space, gym.spaces.Box), "Only Box observations supported."
    rng = np.random.default_rng(seed)
    offset, scale2 = box_norm_stats(env.observation_space)

    # base outputs (vectorized)
    base_out, base_entropy_mean = model_outputs(model, obs_np, meta_obs, use_logits)
    base_arg = np.argmax(base_out, axis=-1)

    vals = []
    agree_hits, agree_total = 0, 0

    for i in range(obs_np.shape[0]):
        s = obs_np[i]
        if s.shape != scale2.shape:
            # the model used the previous actions as additonal observations
            s_additional = s[scale2.shape[0]:]
            s = s[:scale2.shape[0]]
        else:
            s_additional = None
        # TODO find robust solution for terl
        # s_additional = None
        # if s.shape != scale2.shape:
        #     s = s.reshape(scale2.shape)
        s_norm = (s - offset) / scale2
        dirs = random_unit_vectors(s_norm.shape, n_dirs, rng)

        s2_list = []
        for u in dirs:
            s2 = s_norm + radius * u
            s2 = s2 * scale2 + offset
            if clip_to_space:
                s2 = np.clip(s2, env.observation_space.low, env.observation_space.high)
            s2_list.append(s2)

        pair = np.stack([s] + s2_list, axis=0)   # (1+n_dirs, d)
        outs, _ = model_outputs(model, pair, meta_obs, use_logits, s_additional)
        p1 = outs[0]
        for k in range(1, outs.shape[0]):
            p2 = outs[k]
            num = np.linalg.norm(p2 - p1)
            den = np.linalg.norm(s2_list[k-1] - s)
            if den > 0:
                vals.append(num / den)
            a0, a1 = np.argmax(p1), np.argmax(p2)
            agree_hits += int(a0 == a1)
            agree_total += 1

    vals = np.array(vals, dtype=np.float64)
    return {
        "count_pairs": int(vals.size),
        "median_Q": float(np.median(vals)) if vals.size else float("nan"),
        "mean_Q": float(np.mean(vals)) if vals.size else float("nan"),
        "p10_Q": float(np.percentile(vals, 10)) if vals.size else float("nan"),
        "p90_Q": float(np.percentile(vals, 90)) if vals.size else float("nan"),
        "agreement": (agree_hits / agree_total) if agree_total > 0 else float("nan"),
        "entropy": float(base_entropy_mean) if base_entropy_mean is not None else float("nan"),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_dir", type=str, default=None)
    ap.add_argument("--group_name", type=str, default=None)
    ap.add_argument('--base_path', type=str, default=None)
    ap.add_argument("--sample_n", type=int, default=4096, help="How many observations to sample from HDF5.")
    ap.add_argument("--radii", type=str, default="1e-3,1e-2,1e-1")
    ap.add_argument("--n_dirs", type=int, default=8)
    ap.add_argument("--use_logits", action="store_true")
    ap.add_argument("--save_hist", action="store_true")

    # add the compression analysis
    ap.add_argument("--compression_analysis", default=True, type=bool)
    ap.add_argument("--compression_num_episodes", type=int, default=10)
    args = ap.parse_args()

    dirs = resolve_group_name_dirs(args)
    for dataset_dir in tqdm(dirs, desc="Computing Lipschitz metrics"):
        failed_runs = []
        if os.path.basename(dataset_dir) == "groupname_results":
            continue
        out_dir = os.path.join(dataset_dir, "lipschitz_analysis")
        os.makedirs(out_dir, exist_ok=True)

        print('Loading paths and configs...')
        trans_dir = os.path.join(dataset_dir, "transition_recording")
        with open(os.path.join(dataset_dir, "config.json"), "r") as f:
            agent_cfg = json.load(f)
        with open(os.path.join(trans_dir, "config.json"), "r") as f:
            tr_cfg = json.load(f)
        agent_path = os.path.join(dataset_dir, "final.zip")
        env_id = tr_cfg["env_id"]

        print('Loading agent, environment and data...')
        model, algo = load_model(agent_path)
        env = create_environment(env_id)
        assert isinstance(env.action_space, gym.spaces.Discrete), "Only discrete actions supported for now."
        h5_path = os.path.join(trans_dir, "dataset_training.h5")
        obs, actions, episodes, meta_obs = load_transitions(h5_path)

        print('Sampling observations uniformly...')
        if args.sample_n and args.sample_n < len(obs):
            idx = np.random.default_rng(0).choice(len(obs), size=args.sample_n, replace=False)
            obs = obs[idx]
            actions = actions[idx]
            episodes = episodes[idx]

        print('Adding simple dataset stats...')
        action_dist = action_distribution_discrete(env.action_space.n, actions)
        mrl = mean_action_length(actions)

        print('Computing metrics for requested radii...')
        radii = [float(x) for x in args.radii.split(",")]
        summary = {}
        for r in tqdm(radii, desc="Computing metrics for radii"):
            summary[r] = lipschitz_and_agreement(
                model, env, obs, meta_obs,
                radius=r, n_dirs=args.n_dirs,
                use_logits=args.use_logits,
                seed=0, clip_to_space=True
            )

        print('Saving optional histograms...')
        if args.save_hist:
            save_histograms_grid(obs.T, os.path.join(out_dir, "observations_hist.png"), env.observation_space)

        print('Writing report...')
        report = {
            "algo": algo,
            "use_logits": bool(args.use_logits),
            "n_dirs": int(args.n_dirs),
            "radii": radii,
            "action_distribution": action_dist,
            "mean_run_length": mrl,
            "summary": summary,
            "compression_analysis": run_compression(dataset_dir, args.compression_num_episodes)
        }
        with open(os.path.join(out_dir, "metrics.json"), "w") as f:
            json.dump(report, f, indent=2)
        print(f"[Lipschitz] Saved to {os.path.join(out_dir, 'metrics.json')}")
        # except Exception as e:
        #     failed_runs.append(dataset_dir)
        #     print(f"[Lipschitz] Failed to run for {dataset_dir}: {e}")
    print(f"[Lipschitz] Summary: {len(failed_runs)} failed out of {len(dirs)} with {failed_runs}")
