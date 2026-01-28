"""
Pareto-style multi-metric plot across multiple groups with lazy extra axes.

Axes (created only if used):
- Left:      Reward (mean +/- std)
- Right #1:  Accuracy metrics (IF, SAP, SAP+, WMU) with optional std bands
- Right #2:  Lipschitz (ε=0.01) with optional std band (offset)
- Right #3:  Compression with optional std band (offset)

Features:
- Square figure via --fig_size (inches) for 3-per-row LaTeX layouts.
- Per-axis y-limits via CLI (min max).
- Optional std shading via --plot_std.
- SAP/SAP+/WMU grouped colors; line styles synchronized by horizon.
- Saves a separate, compact legend PNG that maps colors to method groups and linestyles to horizons L.
"""

import argparse
import os
import json
import re
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from forecasting_rl.analysis.visualization_helpers.labels import x_labels, text_sizes



def load_results(group_names: list[str], base_dir: str):
    results = {}
    for group_name in group_names:
        seed_path = os.path.join(base_dir, group_name, 'seed_results.json')
        if not os.path.exists(seed_path):
            print(f"[WARN] seed_results.json missing for '{group_name}' at {seed_path}")
            continue
        with open(seed_path, 'r') as f:
            results[group_name] = json.load(f)

        runs = results[group_name].get('runs', [])
        if not runs:
            print(f"[WARN] No runs listed for '{group_name}'. Skipping config load.")
            results[group_name]['config'] = {}
            continue

        cfg_path = os.path.join(runs[0], 'config.json')
        if not os.path.exists(cfg_path):
            print(f"[WARN] config.json not found at {cfg_path}")
            results[group_name]['config'] = {}
            continue
        with open(cfg_path, 'r') as f:
            results[group_name]['config'] = json.load(f)
    return results


def extract_x_axis(results: dict, x_axis: str):
    for group_name in list(results.keys()):
        cfg = results[group_name].get('config', {})
        if x_axis not in cfg:
            print(f"[WARN] x_axis '{x_axis}' missing in config for '{group_name}'. Dropping.")
            results.pop(group_name, None)
            continue
        results[group_name]['x_axis'] = cfg[x_axis]
    return results


def get_groupname_separators(group_names: list[str], base_path: str):
    configs = []
    for group_name in group_names:
        seed_path = os.path.join(base_path, group_name, 'seed_results.json')
        if not os.path.exists(seed_path):
            continue
        with open(seed_path, 'r') as f:
            res = json.load(f)
        runs = res.get('runs', [])
        if not runs:
            continue
        cfg_path = os.path.join(runs[0], 'config.json')
        if not os.path.exists(cfg_path):
            continue
        with open(cfg_path, 'r') as f:
            configs.append(json.load(f))
    if not configs:
        return [], {}

    all_keys = set().union(*(cfg.keys() for cfg in configs))
    separators, constants = [], []
    for key in all_keys:
        values = {cfg.get(key) for cfg in configs}
        (separators if len(values) > 1 else constants).append(key)
    return separators, {k: configs[0].get(k) for k in constants}



def _safe_series(items, mean_getter, std_getter, label):
    xs, ys, ss = [], [], []
    for gname, data in items:
        x = abs(data['x_axis'])
        y = mean_getter(data)
        s = std_getter(data)
        bad_y = (y is None) or (isinstance(y, float) and np.isnan(y))
        if bad_y:
            print(f"[WARN] {label}: missing/NaN for group '{gname}' (x={x}). Skipping.")
            continue
        xs.append(float(x))
        ys.append(float(y))
        if s is None or (isinstance(s, float) and np.isnan(s)):
            ss.append(0.0)
        else:
            ss.append(float(s))
    return np.array(xs), np.array(ys), np.array(ss)


def _extract_horizon(run_key: str) -> int | None:
    m = re.search(r'horizon(\d+)', run_key)
    return int(m.group(1)) if m else None


def _build_linestyle_map(horizons: list[int]):
    base_styles = ['--', ':', '-.']
    unique = sorted(set(horizons))
    style_map = {}
    for i, h in enumerate(unique):
        style_map[h] = base_styles[i % len(base_styles)]
    return style_map


def _mean_dict_values(d: dict | None) -> float | None:
    """Return mean of numeric values in a dict (or None if no numeric values)."""
    if not isinstance(d, dict) or not d:
        return None
    vals = [v for v in d.values() if isinstance(v, (int, float)) and not np.isnan(v)]
    if not vals:
        return None
    return float(np.mean(vals))



def export_compact_legend(save_dir: str, plot_name: str, colors: dict, style_by_h: dict[int, str]):
    """
    Save a compact legend PNG showing:
      - Colors: Reward, SAP, SAP+, IF, WMU
      - Linestyles: horizons L
    """
    plt.rcParams.update(text_sizes[1])
    # proxies for color legend
    color_handles = [
        Line2D([0], [0], color=colors['reward'],    lw=2, label="Reward"),
        # Line2D([0], [0], color=colors['sap'],       lw=2, label="SAP"),
        Line2D([0], [0], color=colors['sap_plus'],  lw=2, label="SAP+"),
        Line2D([0], [0], color=colors['if'],        lw=2, label="IF"),
        Line2D([0], [0], color=colors['wmu'],       lw=2, label="WMU"),
    ]
    color_labels = [h.get_label() for h in color_handles]

    # proxies for linestyle legend (use neutral color)
    style_handles, style_labels = [], []
    for h in sorted(style_by_h.keys()):
        style_handles.append(Line2D([0], [0], color='black', lw=2, linestyle=style_by_h[h]))
        style_labels.append(f"L={h+1}")

    # build separate figure (compact)
    # width chosen to look nice when included under a 3-per-row grid
    fig_legend, axs = plt.subplots(nrows=2 if style_handles else 1, ncols=1, figsize=(4.8, 2.2 if style_handles else 1.2))
    if not isinstance(axs, np.ndarray):
        axs = np.array([axs])

    axs[0].legend(color_handles, color_labels, loc="center", ncol=len(color_handles), frameon=False)
    axs[0].axis('off')

    if style_handles:
        axs[1].legend(style_handles, style_labels, loc="center", ncol=min(6, len(style_handles)), frameon=False, title="Linestyle")
        axs[1].axis('off')

    fig_legend.tight_layout()
    out_png = os.path.join(save_dir, f"{plot_name}_legend.png")
    fig_legend.savefig(out_png, bbox_inches="tight", dpi=300)
    plt.close(fig_legend)
    print(f"[INFO] Saved legend {out_png}")



def create_pareto_plot(
    group_names: list[str],
    x_axis: str = "forecasting_penalty",
    y_axis: list[str] = ("rewards", "SAP", "SAP+", "WMU", "IF", "lipschitz", "compression"),
    name: str | None = None,
    show: bool = False,
    base_path: str = "forl/training/LunarLander-v3/groupname_results",
    separators_to_remove: list[str] = ('total_timesteps', 'group_name', 'timestamp'),
    SAP_runs: list[str] = None,
    SAPplus_runs: list[str] = None,
    plot_std: bool = False,
    plot_std_reward: bool = False,
    ylim_reward: tuple[float, float] | None = None,
    ylim_accuracy: tuple[float, float] | None = None,
    ylim_lipschitz: tuple[float, float] | None = None,
    ylim_compression: tuple[float, float] | None = None,
    fig_size: float = 4.2,           # square inches
    legend_in_plot: bool = False,    # keep figure clean; legend saved separately
    save_legend: bool = True,
    x_axis_log: bool = False,
):
    # Defaults for run-key groups
    if SAP_runs is None:
        SAP_runs = ["horizon1_seq1_usesimFalse_MLP", "horizon1_seq4_usesimFalse_MLP", "horizon9_seq1_usesimFalse_MLP"]
    if SAPplus_runs is None:
        SAPplus_runs = [
            "horizon1_seq1_usesimFalse_hiddenfeatures-2_MLP",
            "horizon1_seq4_usesimFalse_hiddenfeatures-2_MLP",
            "horizon9_seq1_usesimFalse_hiddenfeatures-2_MLP",
        ]

    # Colors (grouped)
    color_reward      = 'tab:blue'
    color_if          = 'tab:purple'
    color_sap         = 'tab:olive'
    color_sap_plus    = 'tab:red'
    color_wmu         = 'tab:green'
    color_lipschitz   = 'tab:purple'
    color_compression = 'tab:brown'

    colors_for_legend = {
        'reward': color_reward,
        'sap': color_sap,
        'sap_plus': color_sap_plus,
        'if': color_if,
        'wmu': color_wmu,
    }

    # Load and prepare
    results = load_results(group_names, base_path)
    results = extract_x_axis(results, x_axis)
    if not results:
        raise RuntimeError("No results to plot after x-axis extraction.")
    items = sorted(results.items(), key=lambda kv: kv[1]['x_axis'])

    # Save dir & plot name
    save_dir = os.path.join(base_path, "pareto_plots")
    os.makedirs(save_dir, exist_ok=True)
    plot_name = f"{x_axis}_{group_names[0].split('_')[1]}"

    # --- create figure and the ONLY axis we always show (SQUARE)
    plt.rcParams.update(text_sizes[1])
    fig, ax_left = plt.subplots(figsize=(fig_size, fig_size*0.75))

    # lazily-created extra axes
    axes = {"acc": None, "lip": None, "cmp": None}  # accuracy, lipschitz, compression

    def ensure_axis(which: str):
        """Create the requested right axis only once, when needed."""
        ax = axes[which]
        if ax is None:
            ax = ax_left.twinx()
            if which == "lip":
                ax.spines["right"].set_position(("axes", 1.12))
                ax.set_frame_on(True); ax.patch.set_visible(False)
            elif which == "cmp":
                ax.spines["right"].set_position(("axes", 1.24))
                ax.set_frame_on(True); ax.patch.set_visible(False)
            axes[which] = ax
        return ax

    handles, labels = [], []

    # --- Rewards (left)
    if "rewards" in y_axis:
        x_r, y_r, s_r = _safe_series(
            items,
            mean_getter=lambda d: d.get('mean_rewards'),
            std_getter=lambda d: d.get('std_rewards'),
            label="Reward"
        )
        if x_r.size > 0:
            (h,) = ax_left.plot(x_r, y_r, marker='o', color=color_reward, label="Reward (mean)")
            if plot_std_reward and np.any(s_r > 0):
                ax_left.fill_between(x_r, y_r - s_r, y_r + s_r, alpha=0.15, color=color_reward)
            handles.append(h); labels.append(h.get_label())
    
        # Build shared linestyle mapping by horizon (across SAP, SAP+, WMU)
    all_horizons = []
    for rk in (SAP_runs + SAPplus_runs):
        h = _extract_horizon(rk.replace("__", "_"))
        if h is not None:
            all_horizons.append(h)
    
    # Also include WMU horizons present in results keys (e.g., mean_wmu_1_results, mean_wmu_4_results, ...)
    for _, d in items:
        for k in d.keys():
            m = re.match(r'mean_wmu_(\d+)_results', k)
            if m:
                all_horizons.append(int(m.group(1)))
    style_by_h = _build_linestyle_map(all_horizons) if all_horizons else {}

    # --- IF (complete forecasting) on accuracy axis (lazy)
    if "IF" in y_axis:
        x_f, y_f, s_f = _safe_series(
            items,
            mean_getter=lambda d: d.get('mean_complete_forecasting'),
            std_getter=lambda d: d.get('std_complete_forecasting'),
            label="IF (complete forecasting)"
        )
        if x_f.size > 0:
            # Extract horizon from group names
            hval = None
            for gname, _ in items:
                m = re.search(r'h(\d+)', gname)
                if m:
                    hval = int(m.group(1))
                    break

            # Shift horizon index down by 1 if possible
            h_for_style = (hval - 1) if hval is not None else None
            ls = style_by_h.get(h_for_style, '--')

            (h,) = ensure_axis("acc").plot(
                x_f, y_f, marker='s', linestyle=ls, color=color_if,
                label=f"IF (hor={h_for_style})" if h_for_style is not None else "IF (mean)"
            )
            if plot_std and np.any(s_f > 0):
                ensure_axis("acc").fill_between(x_f, y_f - s_f, y_f + s_f, alpha=0.15, color=color_if)
            handles.append(h); labels.append(h.get_label())

    # Helper to plot supervised groups on accuracy axis (lazy)
    def _plot_supervised_group(run_keys, friendly_prefix, color):
        for rk in run_keys:
            norm_key = rk.replace("__", "_")
            hval = _extract_horizon(norm_key)
            ls = style_by_h.get(hval, '-')
            def mean_getter(d):
                bucket = d.get('mean_supervised_results') or {}
                return bucket.get(norm_key)
            def std_getter(d):
                bucket = d.get('std_supervised_results') or {}
                return bucket.get(norm_key)
            x_s, y_s, s_s = _safe_series(items, mean_getter, std_getter, f"{friendly_prefix}:{norm_key}")
            if x_s.size > 0:
                ax_acc_local = ensure_axis("acc")
                (hndl,) = ax_acc_local.plot(
                    x_s, y_s, marker='^', linestyle=ls, color=color,
                    label=f"{friendly_prefix} (hor={hval})" if hval is not None else f"{friendly_prefix}"
                )
                if plot_std and np.any(s_s > 0):
                    ax_acc_local.fill_between(x_s, y_s - s_s, y_s + s_s, alpha=0.12, color=color)
                handles.append(hndl); labels.append(hndl.get_label())

    if "SAP" in y_axis and SAP_runs:
        _plot_supervised_group(SAP_runs, "SAP", color_sap)

    if ("SAP+" in y_axis or "SAPplus" in y_axis) and SAPplus_runs:
        _plot_supervised_group(SAPplus_runs, r"$\mathrm{SAP}_{\text{IF}}$", color_sap_plus)

    if "WMU" in y_axis:
        # Find all WMU horizons available across items
        wmu_horizons = set()
        for _, d in items:
            for k in d.keys():
                m = re.match(r'mean_wmu_(\d+)_results', k)
                if m:
                    wmu_horizons.add(int(m.group(1)))
        for h_wmu in sorted(wmu_horizons):
            def mean_getter(d, h=h_wmu):
                return _mean_dict_values(d.get(f'mean_wmu_{h}_results'))
            def std_getter(d, h=h_wmu):
                return _mean_dict_values(d.get(f'std_wmu_{h}_results'))
            x_w, y_w, s_w = _safe_series(items, mean_getter, std_getter, f"WMU(h={h_wmu})")
            if x_w.size > 0:
                ax_acc_local = ensure_axis("acc")
                ls = style_by_h.get(h_wmu, '-')
                (hndl,) = ax_acc_local.plot(
                    x_w, y_w, marker='o', linestyle=ls, color=color_wmu, label=f"WMU (hor={h_wmu})"
                )
                if plot_std and np.any(s_w > 0):
                    ax_acc_local.fill_between(x_w, y_w - s_w, y_w + s_w, alpha=0.12, color=color_wmu)
                handles.append(hndl); labels.append(hndl.get_label())

    if "lipschitz" in y_axis:
        x_l, y_l, s_l = _safe_series(
            items,
            mean_getter=lambda d: d.get('mean_lipschitz_01'),
            std_getter=lambda d: d.get('std_lipschitz_01'),
            label="Lipschitz (ε=0.01)"
        )
        if x_l.size > 0:
            ax_lip = ensure_axis("lip")
            (h,) = ax_lip.plot(x_l, y_l, marker='D', linestyle='-.', color=color_lipschitz, label="Lipschitz (ε=0.01)")
            if plot_std and np.any(s_l > 0):
                ax_lip.fill_between(x_l, y_l - s_l, y_l + s_l, alpha=0.12, color=color_lipschitz)
            handles.append(h); labels.append(h.get_label())

    if "compression" in y_axis:
        x_c, y_c, s_c = _safe_series(
            items,
            mean_getter=lambda d: d.get('mean_compression'),
            std_getter=lambda d: d.get('std_compression'),
            label="Compression"
        )
        if x_c.size > 0:
            ax_cmp = ensure_axis("cmp")
            (h,) = ax_cmp.plot(x_c, y_c, marker='v', linestyle=':', color=color_compression, label="Compression")
            if plot_std and np.any(s_c > 0):
                ax_cmp.fill_between(x_c, y_c - s_c, y_c + s_c, alpha=0.12, color=color_compression)
            handles.append(h); labels.append(h.get_label())

    # Labels
    x_label = x_labels.get(x_axis, x_axis)
    ax_left.set_xlabel(x_label if not x_axis_log else f"log({x_label})")
    ax_left.set_ylabel("Reward")

    # Limits & labels only if the axis exists
    if axes["acc"] is not None:
        axes["acc"].set_ylabel("Accuracy")
        if ylim_accuracy: axes["acc"].set_ylim(*ylim_accuracy)
    if axes["lip"] is not None:
        axes["lip"].set_ylabel("Lipschitz (ε=0.01)")
        if ylim_lipschitz: axes["lip"].set_ylim(*ylim_lipschitz)
    if axes["cmp"] is not None:
        axes["cmp"].set_ylabel("Compression")
        if ylim_compression: axes["cmp"].set_ylim(*ylim_compression)

    # Reward axis limit
    if ylim_reward: ax_left.set_ylim(*ylim_reward)

    ax_left.grid(True, alpha=0.3, linestyle='--')

    if x_axis_log:
        ax_left.set_xscale("symlog", linthresh=0.01)
        ax_left.set_xlim(left=0) 

    # Optional in-figure legend (kept off by default for a clean panel)
    if legend_in_plot and handles:
        ax_left.legend(handles, labels, loc="best", frameon=False)

    # adapt the text sizes to the number of rows
    plt.rcParams.update(text_sizes[6])

    fig.tight_layout()

    # Save
    save_dir = os.path.join(base_path, "pareto_plots")
    os.makedirs(save_dir, exist_ok=True)
    png_path = os.path.join(save_dir, f"{plot_name}.png")
    pdf_path = os.path.join(save_dir, f"{plot_name}.pdf")
    fig.savefig(png_path, bbox_inches="tight", dpi=300)
    # fig.savefig(pdf_path, bbox_inches="tight")
    print(f"[INFO] Saved {png_path}")
    print(f"[INFO] Saved {pdf_path}")

    # Separate legend export (compact)
    if save_legend:
        export_compact_legend(save_dir, plot_name, colors_for_legend, style_by_h)

    if show:
        plt.show()

    # Return axes in order that may or may not exist
    return fig, (ax_left, axes["acc"], axes["lip"], axes["cmp"])


def _pair_to_tuple(p):
    return tuple(map(float, p)) if p else None

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_path", type=str,
                        default="forl/training/highway-fast-v0/HPC_results/groupname_results",
                        help="Directory containing subfolders per group_name with seed_results.json")
    parser.add_argument("--group_names", type=str, nargs='+',
                        default=[
"PPO_h2_addpr_gamma0.99",
"PPO_h2_pen-0.025_addpr_dc0.95_gamma0.99",
"PPO_h2_pen-0.1_addpr_dc0.95_gamma0.99",
"PPO_h2_pen-0.25_addpr_dc0.95_gamma0.99",
"PPO_h2_pen-0.5_addpr_dc0.95_gamma0.99",
                        ])
    parser.add_argument("--x_axis", type=str, default="forecasting_penalty")
    parser.add_argument("--x_axis_log", action="store_true", help="If set, log scale the x-axis", default=False)
    parser.add_argument("--y_axis", type=str, nargs='+',
                        default=["rewards", "IF", "WMU","SAPplus"])
    parser.add_argument("--SAP_runs", type=str, nargs='+',
                        default=["horizon1_seq1_usesimFalse_MLP",
                                 "horizon4_seq1_usesimFalse_MLP",
                                 "horizon9_seq1_usesimFalse_MLP"])
    parser.add_argument("--SAPplus_runs", type=str, nargs='+',
                        default=["horizon1_seq1_usesimFalse_MLP",
                                 "horizon4_seq1_usesimFalse_MLP",
                                 "horizon9_seq1_usesimFalse_MLP"])
    parser.add_argument("--plot_std", action="store_true", help="If set, draw std shading")
    parser.add_argument("--plot_std_reward", action="store_true", help="If set, draw std shading for reward", default=True)
    parser.add_argument("--legend_in_plot", action="store_true", help="Also draw legend inside the figure", default=False)
    parser.add_argument("--no_save_legend", action="store_true", help="Do not save separate legend image", default=False)
    parser.add_argument("--show", action="store_true")

    # Per-axis limits: pass two floats each, e.g. --ylim_reward 250 300
    parser.add_argument("--ylim_reward", type=float, nargs=2, default=[22, 32])
    parser.add_argument("--ylim_accuracy", type=float, nargs=2, default=[0, 10])
    parser.add_argument("--ylim_lipschitz", type=float, nargs=2, default=None)
    parser.add_argument("--ylim_compression", type=float, nargs=2, default=None)

    parser.add_argument("--fig_size", type=float, default=4.2)

    args = parser.parse_args()

    create_pareto_plot(
        args.group_names,
        x_axis=args.x_axis,
        y_axis=args.y_axis,
        base_path=args.base_path,
        SAP_runs=args.SAP_runs,
        SAPplus_runs=args.SAPplus_runs,
        show=args.show,
        plot_std=args.plot_std,
        plot_std_reward=args.plot_std_reward,
        ylim_reward=_pair_to_tuple(args.ylim_reward),
        ylim_accuracy=_pair_to_tuple(args.ylim_accuracy),
        ylim_lipschitz=_pair_to_tuple(args.ylim_lipschitz),
        ylim_compression=_pair_to_tuple(args.ylim_compression),
        x_axis_log=args.x_axis_log,
    )


"""                         LunarLander
                            pen
                            "PPO_h10_pen-0.1_addpr_dc0.95_gamma0.99",
                            "PPO_h10_pen-0.25_addpr_dc0.95_gamma0.99",
                            "PPO_h10_pen-0.5_addpr_dc0.95_gamma0.99",
                            "PPO_h10_pen-0.75_addpr_dc0.95_gamma0.99",
                            "PPO_h10_addpr_gamma0.99",

                            "PPO_h2_pen-0.1_addpr_dc0.95_gamma0.99",
                            "PPO_h2_pen-0.5_addpr_dc0.95_gamma0.99",
                            "PPO_h2_pen-1.0_addpr_dc0.95_gamma0.99",
                            "PPO_h2_pen-1.5_addpr_dc0.95_gamma0.99",
                            "PPO_h2_pen-2.0_addpr_dc0.95_gamma0.99",
                            "PPO_h2_addpr_gamma0.99",

                            "PPO_h5_pen-0.1_addpr_dc0.95_gamma0.99",
                            "PPO_h5_pen-0.5_addpr_dc0.95_gamma0.99",
                            "PPO_h5_pen-0.75_addpr_dc0.95_gamma0.99",
                            "PPO_h5_pen-1.0_addpr_dc0.95_gamma0.99",
                            "PPO_h5_addpr_gamma0.99",

                            loss
                            "PPO_h10_addpr_gamma0.99",                 
                            "PPO_h10_w0.5_addpr_gamma0.99",
                            "PPO_h10_w100_addpr_gamma0.99", 
                            "PPO_h10_w10_addpr_gamma0.99",
                            
                            "PPO_h2_w0.5_addpr_gamma0.99",  
                            "PPO_h2_w10_addpr_gamma0.99",
                            "PPO_h2_addpr_gamma0.99",
                            "PPO_h2_w100_addpr_gamma0.99",
                            
                            "PPO_h5_w0.5_addpr_gamma0.99",
                            "PPO_h5_w10_addpr_gamma0.99",
                            PPO_h5_addpr_gamma0.99
                            "PPO_h5_w100_addpr_gamma0.99",

                            terl
                            "PPO_a0",  "PPO_a0.1",  "PPO_a0.25",  "PPO_a0.5",  "PPO_a0.6",  "PPO_a0.75"

                             
                             tls
                             pen
                            "PPO_h10_addpr_gamma0.99_glosaFalse",
                            "PPO_h10_pen-0.5_addpr_dc0.95_gamma0.99_glosaFalse",
                            "PPO_h10_pen-1.0_addpr_dc0.95_gamma0.99_glosaFalse",
                            "PPO_h10_pen-2.0_addpr_dc0.95_gamma0.99_glosaFalse",


                            "PPO_h2_addpr_gamma0.99_glosaFalse",
                            "PPO_h2_pen-0.5_addpr_dc0.95_gamma0.99_glosaFalse",
                            "PPO_h2_pen-10.0_addpr_dc0.95_gamma0.99_glosaFalse",
                            "PPO_h2_pen-1.0_addpr_dc0.95_gamma0.99_glosaFalse",
                            "PPO_h2_pen-2.0_addpr_dc0.95_gamma0.99_glosaFalse", 
                            "PPO_h2_pen-5.0_addpr_dc0.95_gamma0.99_glosaFalse",


                            "PPO_h5_addpr_gamma0.99_glosaFalse"
                            "PPO_h5_pen-0.5_addpr_dc0.95_gamma0.99_glosaFalse",
                            "PPO_h5_pen-1.0_addpr_dc0.95_gamma0.99_glosaFalse",
                            "PPO_h5_pen-2.0_addpr_dc0.95_gamma0.99_glosaFalse",
                            "PPO_h5_pen-3.0_addpr_dc0.95_gamma0.99_glosaFalse",
                            "PPO_h5_pen-5.0_addpr_dc0.95_gamma0.99_glosaFalse",

                            loss

                            "PPO_h10_addpr_gamma0.99_glosaFalse",
                            "PPO_h10_w0.1_addpr_gamma0.99_glosaFalse",
                            "PPO_h10_w1_addpr_gamma0.99_glosaFalse",
                            "PPO_h10_w100_addpr_gamma0.99_glosaFalse",
                            "PPO_h10_w10_addpr_gamma0.99_glosaFalse",


                            "PPO_h2_addpr_gamma0.99_glosaFalse",
                            "PPO_h2_w0.1_addpr_gamma0.99_glosaFalse",
                            "PPO_h2_w10.0_addpr_gamma0.99_glosaFalse",
                            "PPO_h2_w1.0_addpr_gamma0.99_glosaFalse",


                            "PPO_h5_addpr_gamma0.99_glosaFalse",
                            "PPO_h5_w0.1_addpr_gamma0.99_glosaFalse",
                            "PPO_h5_w10.0_addpr_gamma0.99_glosaFalse",
                            "PPO_h5_w1.0_addpr_gamma0.99_glosaFalse",

                            terl
                            "PPO_a0.0",
                            "PPO_a1.0",
                            "PPO_a5.0",
                            "PPO_a10.0",
                            "PPO_a100.0",


                            highway
                            "PPO_h2_addpr_gamma0.99",
                             "PPO_h2_pen-0.1_addpr_dc0.95_gamma0.99",
                              "PPO_h2_pen-0.25_addpr_dc0.95_gamma0.99",
                               "PPO_h2_pen-0.5_addpr_dc0.95_gamma0.99",
                                "PPO_h2_pen-1.0_addpr_dc0.95_gamma0.99", 
                                
                                
                                "PPO_h5_pen-0.1_addpr_dc0.95_gamma0.99", 
                                "PPO_h5_pen-0.25_addpr_dc0.95_gamma0.99",
                                "PPO_h5_pen-0.5_addpr_dc0.95_gamma0.99",
                                "PPO_h5_pen-1.0_addpr_dc0.95_gamma0.99",
                                 "PPO_h5_addpr_gamma0.99",
                                 
                                 
                                  "PPO_h10_pen-0.05_addpr_dc0.95_gamma0.99",
                                   "PPO_h10_pen-0.25_addpr_dc0.95_gamma0.99"

                                
                                "PPO_h2_w0.1_addpr_gamma0.99",
                                 "PPO_h2_w1.0_addpr_gamma0.99",
                                  "PPO_h2_w10.0_addpr_gamma0.99",

                                   "PPO_h5_w0.1_addpr_gamma0.99_seed42",
                                    "PPO_h5_w1.0_addpr_gamma0.99_seed42",
                                     "PPO_h5_w10.0_addpr_gamma0.99_seed42",

                                      "PPO_h10_w0.1_addpr_gamma0.99_seed42",
                                       "PPO_h10_w1.0_addpr_gamma0.99_seed42",
                                        "PPO_h10_w10.0_addpr_gamma0.99_seed42"
                                
                                terl
                            

                            exforl
                            "h5_0",
                            "h5_0.05",
                            "h5_0.1",
                            "h5_0.25",


                            highway continuous



"PPO_h2_addpr_gamma0.99",
"PPO_h2_pen-0.025_addpr_dc0.95_gamma0.99",
"PPO_h2_pen-0.1_addpr_dc0.95_gamma0.99",
"PPO_h2_pen-0.25_addpr_dc0.95_gamma0.99",
"PPO_h2_pen-0.5_addpr_dc0.95_gamma0.99",

"PPO_h5_pen-0.025_addpr_dc0.95_gamma0.99",
"PPO_h5_pen-0.05_addpr_dc0.95_gamma0.99",
"PPO_h5_pen-0.1_addpr_dc0.95_gamma0.99",
"PPO_h5_pen-0.5_addpr_dc0.95_gamma0.99",
"PPO_h5_addpr_gamma0.99",

"PPO_h10_pen-0.025_addpr_dc0.95_gamma0.99",
"PPO_h10_pen-0.05_addpr_dc0.95_gamma0.99",
"PPO_h10_pen-0.1_addpr_dc0.95_gamma0.99",

"PPO_h2_w0.01_addpr_gamma0.99",
"PPO_h2_w0.1_addpr_gamma0.99",
"PPO_h2_w1_addpr_gamma0.99",
"PPO_h2_w10_addpr_gamma0.99",
"PPO_h2_w25_addpr_gamma0.99",

"PPO_h5_w0.01_addpr_gamma0.99",
"PPO_h5_w0.1_addpr_gamma0.99",
"PPO_h5_w1_addpr_gamma0.99",
"PPO_h5_w10_addpr_gamma0.99",
"PPO_h5_w25_addpr_gamma0.99",

"PPO_h10_w0.01_addpr_gamma0.99",
"PPO_h10_w0.1_addpr_gamma0.99",
"PPO_h10_w1_addpr_gamma0.99",
"PPO_h10_w10_addpr_gamma0.99",
"PPO_h10_w25_addpr_gamma0.99",
"PPO_h10_w50_addpr_gamma0.99"




                            """