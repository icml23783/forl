import sys
import os
import argparse
import numpy as np
import shutil
import bz2
import csv

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analysis_helpers import load_transitions


def split_into_episodes(actions: np.ndarray, episodes: np.ndarray, limit: int | None = None):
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


def run_compression(dataset_dir: str, num_episodes: int):
    h5_path = os.path.join(dataset_dir, "transition_recording", "dataset_training.h5")
    if not os.path.exists(h5_path):
        raise FileNotFoundError(f"Cannot find dataset at: {h5_path}")

    # Load transitions (we only need actions + episode ids here)
    obs, actions, episodes, meta_obs = load_transitions(h5_path)

    # Prepare output dir
    compressed_dir = os.path.join(dataset_dir, "compressed_episodes")
    if os.path.exists(compressed_dir):
        shutil.rmtree(compressed_dir)
    os.makedirs(compressed_dir, exist_ok=True)

    # Gather episodes
    ep_slices = split_into_episodes(actions, episodes, limit=num_episodes)

    summary_rows = []
    bz2_sizes = []
    per_action_bytes = []
    per_action_bytes_list = []
    for ep_id, ep_actions in ep_slices:
        # Round to 1 decimal if float; keep ints as is
        if np.issubdtype(ep_actions.dtype, np.floating):
            arr_to_save = np.round(ep_actions, 1)
        else:
            arr_to_save = ep_actions

        # Save as .npy
        base_name = f"episode_{ep_id}_actions.npy"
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
        per_action_bytes = bz2_bytes / ep_actions.shape[0]
        per_action_bytes_list.append(per_action_bytes)
        summary_rows.append({
            "episode_id": ep_id,
            "num_actions": int(ep_actions.shape[0]),
            "npy_bytes": int(npy_bytes),
            "bz2_bytes": int(bz2_bytes),
            "compression_ratio_npy_over_bz2": float(ratio),
            "bz2_file": os.path.basename(bz2_path),
            "per_action_bytes": int(per_action_bytes),
        })
        bz2_sizes.append(bz2_bytes)

        print(f"[Episode {ep_id}] actions={ep_actions.shape}  npy={npy_bytes} B  bz2={bz2_bytes} B  ratio={ratio:.2f} per_action_bytes={per_action_bytes:.2f}")
        #print(ep_actions)

    # Aggregate stats
    if len(bz2_sizes) == 0:
        print("No episodes found to compress.")
        return

    mean_b = float(np.mean(bz2_sizes))
    std_b = float(np.std(bz2_sizes, ddof=1)) if len(bz2_sizes) > 1 else 0.0

    mean_per_action_bytes = float(np.mean(per_action_bytes_list))
    std_per_action_bytes = float(np.std(per_action_bytes_list, ddof=1)) if len(per_action_bytes_list) > 1 else 0.0

    print("\n== Compression summary (bz2 sizes in bytes) ==")
    print(f"Episodes processed: {len(bz2_sizes)}")
    print(f"Mean: {mean_b:.2f} B")
    print(f"Std:  {std_b:.2f} B")
    print(f"Mean per action bytes: {mean_per_action_bytes:.2f} B")
    print(f"Std per action bytes: {std_per_action_bytes:.2f} B")

    return mean_per_action_bytes

def run_compression_continuous(
    dataset_dir: str,
    num_episodes: int,
    decimals: int = 1,
):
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
    h5_path = os.path.join(dataset_dir, "transition_recording", "dataset_training.h5")
    if not os.path.exists(h5_path):
        raise FileNotFoundError(f"Cannot find dataset at: {h5_path}")

    # Load transitions (we only need actions + episode ids here)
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

    # Gather episodes
    ep_slices = split_into_episodes(actions, episodes, limit=num_episodes)

    summary_rows = []
    bz2_sizes = []
    per_scalar_bytes_list = []

    for ep_id, ep_actions in ep_slices:
        # ep_actions: shape (T, action_dim)
        T, action_dim = ep_actions.shape

        # Quantize continuous actions to fixed grid (e.g. 0.1 for decimals=1)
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

        # IMPORTANT: for continuous actions with shape (T, action_dim),
        # we measure bytes per *scalar* action value:
        num_scalar_actions = T * action_dim
        per_scalar_bytes = bz2_bytes / num_scalar_actions

        per_scalar_bytes_list.append(per_scalar_bytes)
        bz2_sizes.append(bz2_bytes)

        summary_rows.append({
            "episode_id": ep_id,
            "num_timesteps": int(T),
            "action_dim": int(action_dim),
            "num_scalar_actions": int(num_scalar_actions),
            "npy_bytes": int(npy_bytes),
            "bz2_bytes": int(bz2_bytes),
            "compression_ratio_npy_over_bz2": float(ratio),
            "bz2_file": os.path.basename(bz2_path),
            "per_scalar_action_bytes": float(per_scalar_bytes),
        })

        print(
            f"[Episode {ep_id}] actions={ep_actions.shape}  "
            f"npy={npy_bytes} B  bz2={bz2_bytes} B  ratio={ratio:.2f}  "
            f"bytes per scalar action={per_scalar_bytes:.4f}"
        )

    # Aggregate stats
    if len(bz2_sizes) == 0:
        print("No episodes found to compress.")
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

    # Return the main scalar you probably want to log / plot
    return mean_per_scalar_bytes


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dataset_dir",
        type=str,
        default="forl/training/highway-fast-v0/HPC_results/PPO_h2_addpr_gamma0.99_seed42"
    )
    ap.add_argument("--num_episodes", type=int, default=100)
    args = ap.parse_args()

    mean_per_action_bytes = run_compression_continuous(args.dataset_dir, args.num_episodes)
    print(f"Mean per action bytes: {mean_per_action_bytes:.2f} B")
