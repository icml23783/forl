
from typing import List, Tuple
import h5py
import numpy as np
from typing import Union
import json


import os


def _load_obs(run_dir: str) -> np.ndarray:
    h5_path = os.path.join(run_dir, "transition_recording", "dataset_training.h5")
    if not os.path.exists(h5_path):
        raise FileNotFoundError(f"Dataset not found: {h5_path}")
    with h5py.File(h5_path, "r") as f:
        return f["observations"][:]

def load_transitions(h5_path):
    with h5py.File(h5_path, "r") as f:
        obs = f["observations"][:]       # (N+1, obs_dim or dict parts packed)
        actions = f["actions"][:]        # (N,)
        episodes = f["episode"][:]       # (N,)
        if "meta_obs" in f.keys():
            meta_obs = json.loads(f["meta_obs"][()].decode("utf-8"))
        else:
            meta_obs = None
    # Align with actions: use obs[:-1]
    return obs[:-1].astype(np.float32), actions, episodes, meta_obs


def _choose_bins_1d(x: np.ndarray, rmin: float, rmax: float, bins: Union[int, str]) -> np.ndarray:
    if isinstance(bins, int):
        return np.linspace(rmin, rmax, bins + 1)
    if bins == "sturges":
        k = int(np.ceil(np.log2(max(len(x), 1)) + 1))
        return np.linspace(rmin, rmax, max(k, 2) + 1)
    if bins == "fd":
        iqr = np.subtract(*np.percentile(x, [75, 25])) if len(x) > 1 else 0.0
        bw = 2 * iqr / (len(x) ** (1/3) + 1e-12) if len(x) > 1 else 0.0
        if bw <= 0 or not np.isfinite(bw):
            k = 64
        else:
            k = int(np.clip(np.ceil((rmax - rmin) / bw), 16, 256))
        return np.linspace(rmin, rmax, k + 1)
    # fallback
    return np.linspace(rmin, rmax, 65)


def _common_edges_2d(
    all_obs1: List[np.ndarray],
    all_obs2: List[np.ndarray],
    dim1_range: Tuple[float, float],
    dim2_range: Tuple[float, float],
    bins_strategy: Union[str, int, Tuple[int, int]] = "fd",
) -> Tuple[np.ndarray, np.ndarray]:
    r1min, r1max = dim1_range
    r2min, r2max = dim2_range
    if isinstance(bins_strategy, tuple):
        nx, ny = bins_strategy
        x_bins = np.linspace(r1min, r1max, nx + 1)
        y_bins = np.linspace(r2min, r2max, ny + 1)
    else:
        x_concat = np.concatenate([x[(x >= r1min) & (x <= r1max)] for x in all_obs1]) if all_obs1 else np.array([])
        y_concat = np.concatenate([y[(y >= r2min) & (y <= r2max)] for y in all_obs2]) if all_obs2 else np.array([])
        x_bins = _choose_bins_1d(x_concat, r1min, r1max, bins_strategy)
        y_bins = _choose_bins_1d(y_concat, r2min, r2max, bins_strategy)
    return x_bins, y_bins


def _labels_from_dirs(run_dirs: List[str]) -> List[str]:
    return [os.path.basename(d.rstrip("/")) or os.path.basename(os.path.dirname(d.rstrip("/"))) for d in run_dirs]


def _load_actions(run_dir: str) -> np.ndarray:
    h5_path = os.path.join(run_dir, "transition_recording", "dataset_training.h5")
    if not os.path.exists(h5_path):
        raise FileNotFoundError(f"Dataset not found: {h5_path}")
    with h5py.File(h5_path, "r") as f:
        acts = f["actions"][:]  # shape: (N,)
    acts = np.asarray(acts).ravel()
    return acts