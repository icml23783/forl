"""
This script generates heatmaps of state visitation patterns across different dimensions of the observation space.
It computes and visualizes the joint distribution of state values for pairs of observation variables,
allowing for analysis of how the agent explores and exploits different regions of the state space.
Additionally, it computes the JS divergence between each pair of runs for each observation dimension in order to 
"""

import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import itertools
from typing import Dict, List, Optional, Tuple, Union

from analysis_helpers import _choose_bins_1d, _labels_from_dirs, _load_actions, _load_obs, _common_edges_2d

def compare_observation_entropy(
    run_dirs: List[str],
    out_dir: str,
    bins: Union[int, str] = "fd",
    clip_percentiles: Tuple[float, float] = (0.5, 99.5),
    per_dim_range: Optional[dict] = None,  # {dim: (min,max)}
    epsilon: float = 1e-12,
    base: str = "2",                       # "e" for nats, "2" for bits
    save_csv: bool = False,
):
    """
    Computes Shannon entropy for each observation dimension and each run.
    Uses shared histogram bins per dimension across runs for comparability.

    Returns:
        ent_mat: shape (num_runs, D), entropies per run x dimension
    """
    os.makedirs(out_dir, exist_ok=True)
    labels = _labels_from_dirs(run_dirs)
    runs_obs = [_load_obs(rd) for rd in run_dirs]
    D = runs_obs[0].shape[1]

    def _ent_from_p(p: np.ndarray, base: str) -> float:
        # p should be a pmf (nonnegative, sums to 1)
        e = -np.sum(p * np.log(p))
        if base == "2":
            e /= np.log(2.0)
        return float(e)

    ent_mat = np.zeros((len(run_dirs), D), dtype=float)
    csv_rows = [["metric", "dim", "run", "value"]]

    for d in range(D):
        per_run_x = [obs[:, d] for obs in runs_obs]
        # keep finite values only
        per_run_x = [x[np.isfinite(x)] for x in per_run_x]

        # choose a common range per dimension
        if per_dim_range and d in per_dim_range:
            rmin, rmax = per_dim_range[d]
        else:
            lows, highs = [], []
            for x in per_run_x:
                if x.size:
                    lp, hp = np.percentile(x, [clip_percentiles[0], clip_percentiles[1]])
                    lows.append(lp); highs.append(hp)
            rmin, rmax = (float(min(lows)), float(max(highs))) if lows and highs else (0.0, 1.0)

        # shared bin edges per dim
        pooled = np.concatenate([x[(x >= rmin) & (x <= rmax)] for x in per_run_x]) if any(len(x) for x in per_run_x) else np.array([0.0])
        edges = _choose_bins_1d(pooled, rmin, rmax, bins)

        # compute entropy per run for this dimension
        for i, x in enumerate(per_run_x):
            H, _ = np.histogram(x, bins=edges, range=(rmin, rmax))
            p = _safe_prob(H, eps=epsilon)  # smoothed pmf
            ent = _ent_from_p(p, base=base)
            ent_mat[i, d] = ent
            csv_rows.append(["H", d, labels[i], ent])

    # quick summary
    means = ent_mat.mean(axis=1)
    for lbl, m in zip(labels, means):
        unit = "bits" if base == "2" else "nats"
        print(f"[Entropy mean over dims] {lbl}: {m:.4f} {unit}")

    if save_csv:
        out_csv = os.path.join(out_dir, f"obs_entropy_{'bits' if base=='2' else 'nats'}.csv")
        with open(out_csv, "w") as f:
            for row in csv_rows:
                f.write(",".join(map(str, row)) + "\n")
        print(f"Saved: {out_csv}")

    return ent_mat


def _safe_prob(h: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Convert nonnegative histogram counts to a smoothed pmf."""
    h = np.asarray(h, dtype=float) + eps
    s = h.sum()
    return h / s if s > 0 else np.full_like(h, 1.0 / len(h))

def _kl(p: np.ndarray, q: np.ndarray) -> float:
    return float(np.sum(p * (np.log(p) - np.log(q))))

def _js(p: np.ndarray, q: np.ndarray, base: str = "e") -> float:
    """Jensen–Shannon divergence (symmetric). base='e' (nats) or '2' (bits)."""
    m = 0.5 * (p + q)
    js = 0.5 * _kl(p, m) + 0.5 * _kl(q, m)
    if base == "2":
        js /= np.log(2.0)
    return float(js)


def compare_visitations(
    run_dirs: List[str],
    dimension1: Dict,
    dimension2: Dict,
    out_dir: str,
    bins_strategy: Union[str, int, Tuple[int, int]] = "fd",
    scale: str = "log",                  # "log"|"sqrt"|"linear"
    clip_percentile: float = 99.5,       # for shared vmax
    normalize: bool = True,              # normalize hist to probability
    smooth_sigma: Optional[float] = None # requires scipy if used
):
    """
    Saves one heatmap per run under a shared binning and color scale.
    """
    os.makedirs(out_dir, exist_ok=True)

    # Load selected dims
    all_obs1, all_obs2 = [], []
    per_run = []
    for rd in run_dirs:
        obs = _load_obs(rd)
        d1, d2 = dimension1["dim"], dimension2["dim"]
        all_obs1.append(obs[:, d1])
        all_obs2.append(obs[:, d2])
        per_run.append((rd, obs[:, d1], obs[:, d2]))

    # Common bins
    x_bins, y_bins = _common_edges_2d(
        all_obs1, all_obs2,
        (dimension1["min_value"], dimension1["max_value"]),
        (dimension2["min_value"], dimension2["max_value"]),
        bins_strategy=bins_strategy
    )

    # Compute heatmaps (optionally normalized)
    heatmaps = []
    for rd, x, y in per_run:
        H, _, _ = np.histogram2d(x, y, bins=[x_bins, y_bins])
        if normalize:
            total = H.sum()
            if total > 0:
                H = H / total
        # optional smoothing
        if smooth_sigma and smooth_sigma > 0:
            try:
                from scipy.ndimage import gaussian_filter
                H = gaussian_filter(H, sigma=smooth_sigma, mode="nearest")
            except ImportError:
                pass
        heatmaps.append((rd, H))

    # Shared color norm
    stack = np.stack([H for _, H in heatmaps])
    nonzero = stack[stack > 0]
    if nonzero.size > 0:
        vmax = np.percentile(nonzero, clip_percentile)
        vmin = nonzero.min()
    else:
        vmax, vmin = stack.max(), 0.0

    if scale == "log":
        norm = mcolors.LogNorm(vmin=max(vmin, 1e-12), vmax=max(vmax, 1e-12))
    elif scale == "sqrt":
        norm = mcolors.PowerNorm(gamma=0.5, vmin=0.0, vmax=max(vmax, 1e-12))
    else:
        norm = mcolors.Normalize(vmin=0.0, vmax=vmax)

    # Save one per run
    labels = _labels_from_dirs(run_dirs)
    for (rd, H), lbl in zip(heatmaps, labels):
        plt.figure(figsize=(8, 6))
        plt.imshow(
            H.T, origin="lower", aspect="auto",
            extent=[x_bins[0], x_bins[-1], y_bins[0], y_bins[-1]],
            cmap=cm.viridis, norm=norm
        )
        cbar = plt.colorbar()
        cbar.set_label("Probability" if normalize else "Visit count")
        plt.xlabel(f"Dimension {dimension1['dim']}")
        plt.ylabel(f"Dimension {dimension2['dim']}")
        title_scale = {"log":"log", "sqrt":"sqrt", "linear":"linear"}[scale]
        plt.title(f"[{lbl}] State visitation ({title_scale} scale, shared)")
        plt.tight_layout()
        out_path = os.path.join(out_dir, f"visit_heatmap_{lbl}.png")
        plt.savefig(out_path, dpi=150); plt.close()
        print(f"Saved: {out_path}")


def compare_histograms_grid(
    run_dirs: List[str],
    out_dir: str,
    bins: Union[int, str] = "fd",
    clip_percentiles: Tuple[float, float] = (0.5, 99.5),
    per_dim_range: Optional[dict] = None,
    cols: int = 4,
    fig_width: float = 16.0,
    dpi: int = 150,
    out_name: str = "obs_histograms_compare.png",
    density: bool = True  # normalize to probability so different N are comparable
) -> str:
    """
    Overlays per-run hist curves for each observation dimension, on one big figure.
    All runs share the same bin edges per dimension (built from concatenated data or fixed ranges).
    """
    os.makedirs(out_dir, exist_ok=True)
    runs_obs = [ _load_obs(rd) for rd in run_dirs ]
    D = runs_obs[0].shape[1]
    labels = _labels_from_dirs(run_dirs)

    # Decide grid
    rows = int(np.ceil(D / cols))
    fig_height = max(2.6 * rows, 3.0)
    fig, axes = plt.subplots(rows, cols, figsize=(fig_width, fig_height), constrained_layout=True)
    if rows == 1 and cols == 1:
        axes = np.array([axes])
    axes = axes.ravel()

    colors = plt.rcParams['axes.prop_cycle'].by_key().get('color', None) or ["C0","C1","C2","C3","C4","C5","C6","C7","C8","C9"]

    for d in range(D):
        ax = axes[d]
        per_run_x = [obs[:, d] for obs in runs_obs]
        per_run_x = [x[np.isfinite(x)] for x in per_run_x]

        if per_dim_range and d in per_dim_range:
            rmin, rmax = per_dim_range[d]
        else:
            lows, highs = [], []
            for x in per_run_x:
                if x.size:
                    lp, hp = np.percentile(x, [clip_percentiles[0], clip_percentiles[1]])
                    lows.append(lp); highs.append(hp)
            if lows and highs:
                rmin, rmax = float(min(lows)), float(max(highs))
            else:
                rmin, rmax = 0.0, 1.0

        pooled = np.concatenate([x[(x>=rmin)&(x<=rmax)] for x in per_run_x]) if any(len(x)>0 for x in per_run_x) else np.array([0.0])
        edges = _choose_bins_1d(pooled, rmin, rmax, bins)
        centers = 0.5*(edges[:-1] + edges[1:])

        for i, x in enumerate(per_run_x):
            if x.size == 0:
                continue
            H, _ = np.histogram(x, bins=edges, density=density, range=(rmin, rmax))
            ax.plot(centers, H, label=labels[i], linewidth=1.8, alpha=0.9, color=colors[i % len(colors)])

        ax.set_title(f"dim {d}", fontsize=10)
        ax.set_xlabel(f"obs[{d}]", fontsize=9)
        ax.set_ylabel("density" if density else "count", fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.4)

    for i in range(D, rows*cols):
        axes[i].set_visible(False)

    handles, leg_labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, leg_labels, loc="upper center", ncol=min(len(labels), cols))
    fig.suptitle("Observation histograms (shared bins per dim)", fontsize=12, y=0.98)

    out_path = os.path.join(out_dir, out_name)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    print(f"Saved: {out_path}")
    return out_path

def compare_action_histograms(
    run_dirs: List[str],
    out_dir: str,
    density: bool = True,
    out_name: str = "action_hist_compare.png",
    integer_tolerance: float = 1e-6
    ) -> str:
    """
    Grouped bar chart comparing discrete action distributions across runs.
    Assumes actions are discrete (integer-coded).
    """
    os.makedirs(out_dir, exist_ok=True)

    runs_actions = [_load_actions(rd) for rd in run_dirs ]
    labels = [os.path.basename(d.rstrip("/")) or os.path.basename(os.path.dirname(d.rstrip("/"))) for d in run_dirs]

    all_ids = set()
    for a in runs_actions:
        if a.size == 0:
            continue
        if not np.allclose(a, np.round(a), atol=integer_tolerance):
            raise ValueError("Non-integer actions detected. This function only supports discrete action spaces.")
        ids = np.unique(a.astype(int))
        all_ids.update(ids.tolist())

    if not all_ids:
        raise ValueError("No actions found across the provided runs.")

    action_ids = np.array(sorted(all_ids))
    min_id, max_id = int(action_ids.min()), int(action_ids.max())
    range_len = max_id - min_id + 1

    counts_per_run = []
    for a in runs_actions:
        if a.size == 0:
            counts_per_run.append(np.zeros_like(action_ids, dtype=float))
            continue
        a_int = a.astype(int)
        bc = np.bincount(a_int - min_id, minlength=range_len)
        counts = bc[(action_ids - min_id)]
        if density and counts.sum() > 0:
            counts = counts / counts.sum()
        counts_per_run.append(counts.astype(float))

    x = np.arange(len(action_ids))
    num_runs = len(run_dirs)
    bar_w = 0.8 / max(num_runs, 1)
    fig_w = max(8.0, 1.2 * len(action_ids))
    plt.figure(figsize=(fig_w, 5.5))

    for i, counts in enumerate(counts_per_run):
        offset = (i - (num_runs - 1) / 2.0) * bar_w
        plt.bar(x + offset, counts, width=bar_w, label=labels[i], alpha=0.9)

    plt.xticks(x, [str(i) for i in action_ids], rotation=0)
    plt.xlabel("Action ID")
    plt.ylabel("Probability" if density else "Count")
    plt.title("Action distribution (discrete; shared action IDs)")
    plt.grid(True, axis="y", linestyle="--", alpha=0.4)
    plt.legend(loc="best")
    plt.tight_layout()

    out_path = os.path.join(out_dir, out_name)
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved: {out_path}")
    return out_path


def compare_observation_js(
    run_dirs: List[str],
    out_dir: str,
    bins: Union[int, str] = "fd",
    clip_percentiles: Tuple[float, float] = (0.5, 99.5),
    per_dim_range: Optional[dict] = None,  # {dim: (min,max)}
    epsilon: float = 1e-8,
    base: str = "2",                       # "e" for nats, "2" for bits
    save_csv: bool = False,
):
    """
    Computes JS divergence between each pair of runs for each observation dimension.
    Uses shared histogram bins per dimension for comparability.
    """
    os.makedirs(out_dir, exist_ok=True)
    labels = _labels_from_dirs(run_dirs)
    runs_obs = [_load_obs(rd) for rd in run_dirs]
    D = runs_obs[0].shape[1]
    pairs = list(itertools.combinations(range(len(run_dirs)), 2))
    rows_labels = [f"{labels[i]} vs {labels[j]}" for (i, j) in pairs]

    js_mat = np.zeros((len(pairs), D), dtype=float)
    csv_rows = [["metric", "dim", "run_i", "run_j", "value"]]

    for d in range(D):
        per_run_x = [obs[:, d] for obs in runs_obs]
        per_run_x = [x[np.isfinite(x)] for x in per_run_x]

        if per_dim_range and d in per_dim_range:
            rmin, rmax = per_dim_range[d]
        else:
            lows, highs = [], []
            for x in per_run_x:
                if x.size:
                    lp, hp = np.percentile(x, [clip_percentiles[0], clip_percentiles[1]])
                    lows.append(lp); highs.append(hp)
            rmin, rmax = (float(min(lows)), float(max(highs))) if lows and highs else (0.0, 1.0)

        pooled = np.concatenate([x[(x >= rmin) & (x <= rmax)] for x in per_run_x]) if any(len(x) for x in per_run_x) else np.array([0.0])
        edges = _choose_bins_1d(pooled, rmin, rmax, bins)

        pmfs = []
        for x in per_run_x:
            H, _ = np.histogram(x, bins=edges, range=(rmin, rmax))
            pmfs.append(_safe_prob(H, eps=epsilon))

        for pi, (i, j) in enumerate(pairs):
            p = pmfs[i]; q = pmfs[j]
            v = _js(p, q, base=base)
            js_mat[pi, d] = v
            csv_rows.append(["JS", d, labels[i], labels[j], v])

    if save_csv:
        out_csv = os.path.join(out_dir, f"obs_js_{'bits' if base=='2' else 'nats'}.csv")
        with open(out_csv, "w") as f:
            for row in csv_rows:
                f.write(",".join(map(str, row)) + "\n")
        print(f"Saved: {out_csv}")

    # quick summary in logs
    pair_means = js_mat.mean(axis=1)
    for lbl, m in zip(rows_labels, pair_means):
        print(f"[JS mean over dims] {lbl}: {m:.4g}")

    return js_mat


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run_dirs", nargs="+", required=False, help="One or more run directories", default=[
        None,
        None,
        None
    ])
    p.add_argument("--dim1", type=int, default=0)
    p.add_argument("--dim2", type=int, default=1)
    p.add_argument("--dim1_min", type=float, default=-1.5)
    p.add_argument("--dim1_max", type=float, default=1.5)
    p.add_argument("--dim2_min", type=float, default=-0.5)
    p.add_argument("--dim2_max", type=float, default=1.5)
    p.add_argument("--out_dir", type=str, default="comparison_outputs")
    # options
    p.add_argument("--bins_strategy", type=str, default="fd")        # "fd"|"sturges"|int -> if int, pass as string and cast below
    p.add_argument("--scale", type=str, default="log")
    p.add_argument("--clip_percentile", type=float, default=99.5)
    p.add_argument("--normalize_heatmap", action="store_true")
    p.add_argument("--smooth_sigma", type=float, default=0.0)
    p.add_argument("--hist_bins", type=str, default="fd")            # for histograms
    p.add_argument("--hist_clip", type=float, nargs=2, default=(0.5, 99.5))
    p.add_argument("--hist_cols", type=int, default=4)
    p.add_argument("--hist_density", action="store_true")
    p.add_argument("--plot_actions", action="store_true", default=True)
    p.add_argument("--actions_density", action="store_true", default=True)
    p.add_argument("--actions_out_name", type=str, default="action_hist_compare.png")
    # JS options
    p.add_argument("--compare_js", action="store_true", default=True)
    p.add_argument("--js_bins", type=str, default="fd")              # "fd"|"sturges"|int
    p.add_argument("--js_clip", type=float, nargs=2, default=(0.5, 99.5))
    p.add_argument("--js_eps", type=float, default=1e-8)
    p.add_argument("--js_base", type=str, default="2")               # "e" or "2"
    p.add_argument("--js_csv", action="store_true", default=True)
    # entropy options
    p.add_argument("--compute_entropy", action="store_true", default=True)
    p.add_argument("--ent_bins", type=str, default=100)            # "fd"|"sturges"|int
    p.add_argument("--ent_clip", type=float, nargs=2, default=(0.5, 99.5))
    p.add_argument("--ent_eps", type=float, default=1e-12)
    p.add_argument("--ent_base", type=str, default="2")             # "e" or "2"
    p.add_argument("--ent_csv", action="store_true", default=False)

    args = p.parse_args()

    # cast possible int for strategies
    bins_strategy = int(args.bins_strategy) if args.bins_strategy.isdigit() else args.bins_strategy
    hist_bins = int(args.hist_bins) if args.hist_bins.isdigit() else args.hist_bins
    js_bins = int(args.js_bins) if args.js_bins.isdigit() else args.js_bins
    ent_bins = int(args.ent_bins) # if args.ent_bins.isdigit() else args.ent_bins

    os.makedirs(args.out_dir, exist_ok=True)

    dim1 = {"dim": args.dim1, "min_value": args.dim1_min, "max_value": args.dim1_max}
    dim2 = {"dim": args.dim2, "min_value": args.dim2_min, "max_value": args.dim2_max}

    # comparable visitation heatmaps (one per run, shared scaling)
    compare_visitations(
        run_dirs=args.run_dirs,
        dimension1=dim1,
        dimension2=dim2,
        out_dir=args.out_dir,
        bins_strategy=bins_strategy,
        scale=args.scale,
        clip_percentile=args.clip_percentile,
        normalize=args.normalize_heatmap,
        smooth_sigma=(args.smooth_sigma if args.smooth_sigma > 0 else None),
    )

    # comparative histograms (one big figure)
    compare_histograms_grid(
        run_dirs=args.run_dirs,
        out_dir=args.out_dir,
        bins=hist_bins,
        clip_percentiles=tuple(args.hist_clip),
        cols=args.hist_cols,
        density=args.hist_density
    )

    if args.plot_actions:
        compare_action_histograms(
            run_dirs=args.run_dirs,
            out_dir=args.out_dir,
            density=args.actions_density,
            out_name=args.actions_out_name
        )

    if args.compare_js:
        compare_observation_js(
            run_dirs=args.run_dirs,
            out_dir=args.out_dir,
            bins=js_bins,
            clip_percentiles=tuple(args.js_clip),
            epsilon=args.js_eps,
            base=args.js_base,
            save_csv=args.js_csv
        )
    
    if args.compute_entropy:
        compare_observation_entropy(
            run_dirs=args.run_dirs,
            out_dir=args.out_dir,
            bins=ent_bins,
            clip_percentiles=tuple(args.ent_clip),
            epsilon=args.ent_eps,
            base=args.ent_base,
            save_csv=args.ent_csv
        )

if __name__ == "__main__":
    main()
