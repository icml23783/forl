import argparse, json, os, math, sys, shutil, bz2
import numpy as np
import torch as th
import gymnasium as gym
import h5py
import matplotlib.pyplot as plt
from itertools import groupby
from tqdm import tqdm
from typing import Optional, Tuple, List

# --- Project imports ---
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from analysis_helpers import load_transitions
from stable_baselines3 import PPO, A2C
from common.utils import create_environment
from common.helpers import reconstruct_from_meta  # keep this to support dict obs
from common.utils import resolve_group_name_dirs


# ============================================================
#  Helpers: model loading, normalization, random dirs
# ============================================================

def load_model(agent_path: str):
    """
    Try loading the agent with PPO or A2C.
    """
    for Algo in (PPO, A2C):
        try:
            m = Algo.load(agent_path)
            return m, Algo.__name__
        except Exception:
            pass
    raise RuntimeError(f"Failed to load agent with PPO/A2C at {agent_path}.")


def box_norm_stats(space: gym.spaces.Box) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute normalization statistics to roughly map Box obs to [-1, 1].
    """
    low = np.array(space.low, dtype=np.float32)
    high = np.array(space.high, dtype=np.float32)
    scale = high - low
    scale[~np.isfinite(scale)] = 2.0
    offset = (high + low) / 2.0
    offset[~np.isfinite(offset)] = 0.0
    scale2 = np.where(scale == 0, 1.0, scale / 2.0)  # map roughly to [-1, 1]
    return offset, scale2


def random_unit_vectors(shape, n: int, rng: np.random.Generator) -> np.ndarray:
    """
    Generate n random unit vectors of given shape.
    Returns array of shape (n, *shape).
    """
    v = rng.normal(size=(n,) + shape).astype(np.float32)
    v_flat = v.reshape(n, -1)
    norms = np.linalg.norm(v_flat, axis=1, keepdims=True)
    norms = np.maximum(1e-12, norms)
    v_flat /= norms
    return v_flat.reshape((n,) + shape)


def save_histograms_grid(data_T: np.ndarray, outpath: str, obs_space: gym.spaces.Box, n_bins: int = 50):
    """
    data_T: shape (obs_dim, N)  — one histogram per dimension.
    """
    n_vars = data_T.shape[0]
    cols = int(math.ceil(math.sqrt(n_vars)))
    rows = int(math.ceil(n_vars / cols))
    min_x = np.array(obs_space.low).ravel()
    max_x = np.array(obs_space.high).ravel()

    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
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


# ============================================================
#  Continuous compression (actions.shape = (T, action_dim))
# ============================================================

def split_into_episodes(actions: np.ndarray, episodes: np.ndarray, limit: Optional[int] = None):
    """Return a list of (episode_id, actions_array) up to `limit` episodes."""
    unique_eps = np.unique(episodes)
    result = []
    for i, ep_id in enumerate(unique_eps):
        if limit is not None and i >= limit:
            break
        ep_mask = (episodes == ep_id)
        ep_actions = actions[ep_mask]
        if ep_actions.size == 0:
            continue
        result.append((ep_id, ep_actions))
    return result


def run_compression_continuous(
    dataset_dir: str,
    num_episodes: int,
    decimals: int = 1,
) -> Optional[float]:
    """
    Compression analysis for continuous action spaces.

    Assumes:
        actions.shape == (num_transitions, action_dim)
        actions are floats (continuous control).

    Steps:
      - load transitions
      - split into episodes
      - quantize actions to `decimals` places (e.g. 0.1 grid for decimals=1)
      - save as .npy
      - compress with bzip2
      - compute bytes per *scalar* action value
    """
    from analysis_helpers import load_transitions

    h5_path = os.path.join(dataset_dir, "transition_recording", "dataset_training.h5")
    if not os.path.exists(h5_path):
        raise FileNotFoundError(f"Cannot find dataset at: {h5_path}")

    obs, actions, episodes, meta_obs = load_transitions(h5_path)

    if not np.issubdtype(actions.dtype, np.floating):
        raise TypeError(
            f"run_compression_continuous expects float actions, got dtype={actions.dtype}"
        )

    # Prepare output dir
    compressed_dir = os.path.join(dataset_dir, "compressed_episodes_continuous")
    if os.path.exists(compressed_dir):
        shutil.rmtree(compressed_dir)
    os.makedirs(compressed_dir, exist_ok=True)

    ep_slices = split_into_episodes(actions, episodes, limit=num_episodes)

    bz2_sizes: List[int] = []
    per_scalar_bytes_list: List[float] = []

    for ep_id, ep_actions in ep_slices:
        # ep_actions: shape (T, action_dim)
        T, action_dim = ep_actions.shape

        # Quantize continuous actions to fixed grid
        arr_to_save = np.round(ep_actions, decimals=decimals).astype(np.float32)

        # Save as .npy
        base_name = f"episode_{ep_id}_actions_continuous.npy"
        npy_path = os.path.join(compressed_dir, base_name)
        np.save(npy_path, arr_to_save)

        # Compress with bzip2
        bz2_path = npy_path + ".bz2"
        with open(npy_path, "rb") as f:
            raw = f.read()
        compressed = bz2.compress(raw)
        with open(bz2_path, "wb") as f:
            f.write(compressed)

        # Stats
        npy_bytes = os.path.getsize(npy_path)
        bz2_bytes = os.path.getsize(bz2_path)
        ratio = (npy_bytes / bz2_bytes) if bz2_bytes > 0 else float("inf")

        num_scalar_actions = T * action_dim
        per_scalar_bytes = bz2_bytes / num_scalar_actions

        per_scalar_bytes_list.append(per_scalar_bytes)
        bz2_sizes.append(bz2_bytes)

        print(
            f"[Compression][Episode {ep_id}] actions={ep_actions.shape}  "
            f"npy={npy_bytes} B  bz2={bz2_bytes} B  ratio={ratio:.2f}  "
            f"bytes per scalar action={per_scalar_bytes:.4f}"
        )

    if len(bz2_sizes) == 0:
        print("[Compression] No episodes found to compress.")
        return None

    mean_b = float(np.mean(bz2_sizes))
    std_b = float(np.std(bz2_sizes, ddof=1)) if len(bz2_sizes) > 1 else 0.0

    mean_per_scalar_bytes = float(np.mean(per_scalar_bytes_list))
    std_per_scalar_bytes = (
        float(np.std(per_scalar_bytes_list, ddof=1))
        if len(per_scalar_bytes_list) > 1
        else 0.0
    )

    print("\n== Compression summary (bz2 sizes in bytes) ==")
    print(f"Episodes processed: {len(bz2_sizes)}")
    print(f"Mean bz2: {mean_b:.2f} B")
    print(f"Std bz2:  {std_b:.2f} B")
    print(f"Mean bytes per scalar action: {mean_per_scalar_bytes:.6f} B")
    print(f"Std bytes per scalar action:  {std_per_scalar_bytes:.6f} B")

    return mean_per_scalar_bytes


# ============================================================
#  Model outputs: continuous (mean actions)
# ============================================================

@th.no_grad()
def model_outputs_continuous(
    model,
    obs_np: np.ndarray,
    meta_obs: Optional[dict],
    s_additional: Optional[np.ndarray] = None,
):
    """
    Return (mean_actions, entropy_mean).

    mean_actions: shape (N, action_dim)
    entropy_mean: scalar (mean over batch)
    """
    device = model.device
    obs_t = th.as_tensor(obs_np, dtype=th.float32, device=device)

    if s_additional is not None:
        s_additional_t = (
            th.as_tensor(s_additional, dtype=th.float32, device=device)
            .unsqueeze(0)
            .repeat(obs_t.shape[0], 1)
        )
        obs_t = th.cat([obs_t, s_additional_t], dim=1)

    obs_recon = reconstruct_from_meta(obs_t, meta_obs) if meta_obs is not None else obs_t

    dist = model.policy.get_distribution(obs_recon)
    base_d = getattr(dist, "distribution", None)
    if base_d is None or not hasattr(base_d, "mean"):
        raise RuntimeError("Expected DiagGaussian-like distribution with `.mean`.")

    mean_actions = base_d.mean  # (N, action_dim) or (N, ..., action_dim)
    if mean_actions.ndim > 2:
        mean_actions = mean_actions.view(mean_actions.shape[0], -1)

    entropy = dist.entropy()
    entropy_mean = None
    if entropy is not None:
        if isinstance(entropy, th.Tensor):
            entropy_mean = float(entropy.mean().item())
        else:
            entropy_mean = float(np.mean(entropy))

    return mean_actions.detach().cpu().numpy(), entropy_mean


# ============================================================
#  Lipschitz proxy for continuous actions
# ============================================================

def lipschitz_continuous(
    model,
    env,
    obs_np: np.ndarray,
    meta_obs: Optional[dict],
    radius: float,
    n_dirs: int,
    seed: int = 0,
    clip_to_space: bool = True,
    action_agreement_tol: float = 1e-2,
):
    """
    Lipschitz proxy for continuous control:
        Q(s,s') = ||mu(s') - mu(s)||_2 / ||s' - s||_2

    We sample random directions in normalized state space.
    "agreement" is defined as ||mu(s') - mu(s)|| < tol.
    """
    assert isinstance(env.observation_space, gym.spaces.Box), "Only Box observations supported."
    assert isinstance(env.action_space, gym.spaces.Box), "This script is for continuous action spaces only."

    rng = np.random.default_rng(seed)
    offset, scale2 = box_norm_stats(env.observation_space)

    vals = []
    agree_hits, agree_total = 0, 0

    # base entropy (not used in loop, just recorded once)
    base_out, base_entropy_mean = model_outputs_continuous(model, obs_np, meta_obs)

    for i in range(obs_np.shape[0]):
        s_full = obs_np[i]

        # separate base obs and optional additional components
        if s_full.shape != scale2.shape:
            s_additional = s_full[scale2.shape[0]:]
            s = s_full[:scale2.shape[0]]
        else:
            s_additional = None
            s = s_full

        s_norm = (s - offset) / scale2
        dirs = random_unit_vectors(s_norm.shape, n_dirs, rng)

        s2_list = []
        for u in dirs:
            s2 = s_norm + radius * u
            s2 = s2 * scale2 + offset
            if clip_to_space:
                s2 = np.clip(s2, env.observation_space.low, env.observation_space.high)
            s2_list.append(s2)

        pair = np.stack([s] + s2_list, axis=0)  # (1 + n_dirs, obs_dim)
        outs, _ = model_outputs_continuous(model, pair, meta_obs, s_additional)
        a1 = outs[0]

        for k in range(1, outs.shape[0]):
            a2 = outs[k]
            num = np.linalg.norm(a2 - a1)
            den = np.linalg.norm(s2_list[k - 1] - s)
            if den > 0:
                vals.append(num / den)

            # "agreement" = actions very similar
            if num < action_agreement_tol:
                agree_hits += 1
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


# ============================================================
#  Main script
# ============================================================

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_dir", type=str, default=None)
    ap.add_argument("--group_name", type=str, default=None)
    ap.add_argument("--base_path", type=str, default="forl/training/highway-fast-v0/HPC_results")
    ap.add_argument("--sample_n", type=int, default=4096, help="How many observations to sample from HDF5.")
    ap.add_argument("--radii", type=str, default="1e-3,1e-2,1e-1")
    ap.add_argument("--n_dirs", type=int, default=8)
    ap.add_argument("--save_hist", action="store_true")

    # compression analysis config
    ap.add_argument("--compression_analysis", default=True, type=bool)
    ap.add_argument("--compression_num_episodes", type=int, default=10)
    ap.add_argument("--compression_decimals", type=int, default=1)

    args = ap.parse_args()

    dirs = resolve_group_name_dirs(args)
    failed_runs = []

    for dataset_dir in tqdm(dirs, desc="Computing continuous Lipschitz metrics"):
        if os.path.basename(dataset_dir) == "groupname_results":
            continue

        out_dir = os.path.join(dataset_dir, "lipschitz_analysis_continuous")
        os.makedirs(out_dir, exist_ok=True)

        print("\n=== Dataset:", dataset_dir, "===")
        print("Loading paths and configs...")
        trans_dir = os.path.join(dataset_dir, "transition_recording")
        with open(os.path.join(dataset_dir, "config.json"), "r") as f:
            agent_cfg = json.load(f)
        with open(os.path.join(trans_dir, "config.json"), "r") as f:
            tr_cfg = json.load(f)
        agent_path = os.path.join(dataset_dir, "best_model.zip")
        env_id = tr_cfg["env_id"]

        print("Loading agent, environment and data...")
        model, algo = load_model(agent_path)
        env = create_environment(env_id)
        if not isinstance(env.observation_space, gym.spaces.Box):
            raise AssertionError("Lipschitz analysis only supports Box observations.")
        if not isinstance(env.action_space, gym.spaces.Box):
            raise AssertionError("This script is for continuous action spaces (Box actions) only.")

        h5_path = os.path.join(trans_dir, "dataset_training.h5")
        obs, actions, episodes, meta_obs = load_transitions(h5_path)

        print("Sampling observations uniformly...")
        if args.sample_n and args.sample_n < len(obs):
            idx = np.random.default_rng(0).choice(len(obs), size=args.sample_n, replace=False)
            obs = obs[idx]
            actions = actions[idx]
            episodes = episodes[idx]

        print("Computing Lipschitz metrics for requested radii...")
        radii = [float(x) for x in args.radii.split(",")]
        summary = {}
        for r in tqdm(radii, desc="Radii", leave=False):
            summary[r] = lipschitz_continuous(
                model, env, obs, meta_obs,
                radius=r, n_dirs=args.n_dirs,
                seed=0, clip_to_space=True,
            )

        if args.save_hist:
            print("Saving observation histograms...")
            save_histograms_grid(
                obs[:, : env.observation_space.shape[0]].T,
                os.path.join(out_dir, "observations_hist.png"),
                env.observation_space,
            )

        comp_metric = None
        if args.compression_analysis:
            print("Running compression analysis (continuous)...")
            comp_metric = run_compression_continuous(
                dataset_dir,
                args.compression_num_episodes,
                decimals=args.compression_decimals,
            )

        print("Writing report...")
        report = {
            "algo": algo,
            "n_dirs": int(args.n_dirs),
            "radii": radii,
            "summary": summary,
            "compression_analysis": comp_metric,
        }
        with open(os.path.join(out_dir, "metrics.json"), "w") as f:
            json.dump(report, f, indent=2)
        print(f"[Lipschitz-Continuous] Saved to {os.path.join(out_dir, 'metrics.json')}")


    print(f"[Lipschitz-Continuous] Summary: {len(failed_runs)} failed out of {len(dirs)} with {failed_runs}")