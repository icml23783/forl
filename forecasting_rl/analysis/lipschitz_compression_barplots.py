import argparse
import os
import json
import numpy as np
import matplotlib.pyplot as plt

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from forecasting_rl.analysis.visualization_helpers.labels import x_labels, text_sizes

# --------------------------- Minimal IO helpers ---------------------------

def load_results(group_names, base_dir):
    results = {}
    for g in group_names:
        p = os.path.join(base_dir, g, 'seed_results.json')
        if not os.path.exists(p):
            print(f"[WARN] Missing: {p}")
            continue
        with open(p, 'r') as f:
            results[g] = json.load(f)
        # try add config for x-axis label
        runs = results[g].get('runs', [])
        if runs:
            cfg_path = os.path.join(os.path.dirname(base_dir), os.path.basename(runs[0]), 'config.json')
            if os.path.exists(cfg_path):
                with open(cfg_path, 'r') as f:
                    results[g]['config'] = json.load(f)
            else:
                results[g]['config'] = {}
        else:
            results[g]['config'] = {}
    return results


def get_groupname_separators(group_names, base_path):
    configs = []
    for g in group_names:
        p = os.path.join(base_path, g, 'seed_results.json')
        if not os.path.exists(p):
            continue
        with open(p, 'r') as f:
            res = json.load(f)
        runs = res.get('runs', [])
        if not runs:
            continue
        cfgp = os.path.join(runs[0], 'config.json')
        if not os.path.exists(cfgp):
            continue
        with open(cfgp, 'r') as f:
            configs.append(json.load(f))
    if not configs:
        return [], {}
    all_keys = set().union(*(c.keys() for c in configs))
    seps, consts = [], []
    for k in all_keys:
        vals = {c.get(k) for c in configs}
        (seps if len(vals) > 1 else consts).append(k)
    return seps, {k: configs[0].get(k) for k in consts}


def create_plot_name(separator, cfg):
    name = f"separator_{separator}_"
    if 'algorithm' in cfg:                name += f"{cfg['algorithm']}"
    if 'forecast_horizon' in cfg:         name += f"_h{cfg['forecast_horizon']}"
    if cfg.get('forecasting_penalty', 0): name += f"_pen{cfg['forecasting_penalty']}"
    if cfg.get('forecasting_loss_weight', 0): name += f"_w{cfg['forecasting_loss_weight']}"
    if cfg.get('buffer_penalty', False) and cfg.get('forecasting_penalty', 0) > 0: name += "_buffer"
    if cfg.get('direct_penalty', False) and cfg.get('forecasting_penalty', 0) > 0: name += "_direct"
    if 'add_predictions_to_state' in cfg: name += "_addpr" if cfg['add_predictions_to_state'] else "_noaddpr"
    if cfg.get('forecasting_penalty_delay', 0): name += f"_d{cfg['forecasting_penalty_delay']}"
    if cfg.get('forecasting_penalty_decay') is not None and cfg.get('forecasting_penalty', 0) != 0:
        name += f"_dc{cfg['forecasting_penalty_decay']}"
    if 'gamma' in cfg:                     name += f"_gamma{cfg['gamma']}"
    if cfg.get('glosa_active'):            name += f"_glosa{cfg['glosa_active']}"
    return name

# --------------------------- Core plotting ---------------------------

def _collect_series(items, x_key, mean_key, std_key, label_for_warn):
    xs, xticklabels, means, stds = [], [], [], []
    for gname, data in items:
        # x label (from config or fallback to group name)
        cfg = data.get('config', {})
        xval_raw = cfg.get(x_key, gname)

        # numeric for sorting/position if possible (use absolute)
        try:
            xfloat = abs(float(xval_raw))
            xlabel = f"{xfloat:g}"  # pretty numeric label without minus
        except Exception:
            xfloat = None
            # if it's a string like "-0.5", remove leading minus for display
            xlabel = str(xval_raw).lstrip('-')

        m = data.get(mean_key, None)
        s = data.get(std_key, None)

        # allow dicts (rare) by averaging their values
        if isinstance(m, dict):
            mv = [v for v in m.values() if isinstance(v, (int, float)) and not np.isnan(v)]
            m = float(np.mean(mv)) if mv else None
        if isinstance(s, dict):
            sv = [v for v in s.values() if isinstance(v, (int, float)) and not np.isnan(v)]
            s = float(np.mean(sv)) if sv else 0.0

        bad = (m is None) or (isinstance(m, float) and np.isnan(m))
        if bad:
            print(f"[WARN] {label_for_warn}: missing/NaN for group '{gname}' (x={xval_raw}). Skipping.")
            continue
        if s is None or (isinstance(s, float) and np.isnan(s)):
            s = 0.0

        xs.append(xfloat if xfloat is not None else len(xs))
        xticklabels.append(xlabel)
        means.append(float(m))
        stds.append(float(s))
    return np.array(xs), xticklabels, np.array(means), np.array(stds)


def _collect_rewards_for_items(items_sorted):
    """Aligned reward series (mean/std) matching items_sorted length; NaN where missing."""
    r_means, r_stds = [], []
    for gname, data in items_sorted:
        m = data.get('mean_rewards', np.nan)
        s = data.get('std_rewards', 0.0)
        if m is None or (isinstance(m, float) and np.isnan(m)):
            r_means.append(np.nan)
            r_stds.append(0.0)
        else:
            r_means.append(float(m))
            if s is None or (isinstance(s, float) and np.isnan(s)):
                r_stds.append(0.0)
            else:
                r_stds.append(float(s))
    return np.array(r_means), np.array(r_stds)


def _bar(ax, xticklabels, vals, errs, color, annotate, bar_width, rotation):
    idx = np.arange(len(vals))
    bars = ax.bar(
        idx, vals,
        yerr=errs if np.any(errs > 0) else None,
        capsize=3 if np.any(errs > 0) else 0,
        color=color, alpha=0.9, width=bar_width
    )
    ax.set_xticks(idx)
    ax.set_xticklabels(xticklabels, rotation=rotation, ha='right' if rotation else 'center')
    if annotate:
        for b, v in zip(bars, vals):
            ax.annotate(f"{v:.3g}", xy=(b.get_x() + b.get_width()/2, b.get_height()),
                        xytext=(0, 3), textcoords="offset points",
                        ha='center', va='bottom', fontsize=9)
    return bars


def _overlay_reward_line(ax_base, x_positions, means, stds, color, ylim, draw_std):
    """
    Draw reward line on a hidden twin y-axis so we can set limits without showing an axis.
    """
    ax_r = ax_base.twinx()
    # Hide axis visuals
    ax_r.spines['right'].set_visible(False)
    ax_r.tick_params(right=False, labelright=False)
    ax_r.set_ylabel("")
    ax_r.grid(False)

    # Plot
    (line,) = ax_r.plot(x_positions, means, marker='o', linestyle='-', color=color, label="Reward")
    if draw_std and np.any(stds > 0):
        ax_r.fill_between(x_positions, means - stds, means + stds, alpha=0.15, color=color)

    # Limits respected even though axis is hidden
    if ylim is not None:
        ax_r.set_ylim(*ylim)

    # Keep reward on top
    line.set_zorder(3)
    return ax_r, line


def create_barplots(
    group_names,
    base_path,
    x_axis="forecasting_penalty",
    lipschitz_eps=0.01,               # 0.001, 0.01, 0.1
    fig_size=4.2,                     # square inches
    ylim_compression=None,
    ylim_lipschitz=None,
    annotate=False,
    sort_by="x",                      # "x", "compression", "lipschitz"
    rotation=0,                       # x tick label rotation
    bar_width=0.8,
    dpi=300,
    show=False,
    # NEW for reward overlay:
    plot_reward_line=True,
    reward_line_std=False,
    ylim_reward_line=None,
    reward_line_color="tab:blue",
):
    # Load
    results = load_results(group_names, base_path)
    for r in results.values():
        cfg = r.get('config', {})
        cfg[x_axis] = abs(cfg[x_axis])
    # Keep only those with the x_axis present (if possible)
    filtered = {g: r for g, r in results.items() if r}
    items = list(filtered.items())

    # Sorting key
    def _xval_key(item):
        cfg = item[1].get('config', {})
        try:
            return float(cfg.get(x_axis, 0.0))
        except Exception:
            return str(cfg.get(x_axis, ""))

    # Prepare naming bits
    seps, const_cfg = get_groupname_separators(list(filtered.keys()), base_path)
    for drop in ('total_timesteps', 'group_name', 'timestamp'):
        if drop in seps:
            seps.remove(drop)
    sep = seps[0] if seps else x_axis
    plot_name_root = create_plot_name(sep, const_cfg) if const_cfg else f"bars_{sep}"

    save_dir = os.path.join(base_path, "bars")
    os.makedirs(save_dir, exist_ok=True)

    # ---------------- Compression ----------------
    items_sorted = items
    if sort_by == "x":
        items_sorted = sorted(items, key=_xval_key)
    elif sort_by == "compression":
        tmp = []
        for it in items:
            m = it[1].get('mean_compression')
            if m is None or (isinstance(m, float) and np.isnan(m)):
                print(f"[WARN] Compression: missing for '{it[0]}', excluded from sorting.")
                continue
            tmp.append((it, float(m)))
        items_sorted = [t[0] for t in sorted(tmp, key=lambda z: z[1])]

    xs, labels, cm, cs = _collect_series(
        items_sorted,
        x_key=x_axis,
        mean_key='mean_compression',
        std_key='std_compression',
        label_for_warn='Compression'
    )

    if len(cm) > 0:
        fig_c, ax_c = plt.subplots(figsize=(fig_size, fig_size))
        bars = _bar(ax_c, labels, cm, cs, color='tab:brown', annotate=annotate, bar_width=bar_width, rotation=rotation)
        ax_c.set_ylabel("Compression", fontsize=16)
        x_label = x_labels.get(x_axis, x_axis)
        ax_c.set_xlabel(x_label, fontsize=22)
        if ylim_compression: ax_c.set_ylim(*ylim_compression)
        ax_c.grid(True, axis='y', alpha=0.3, linestyle='--')

        # Reward overlay (hidden axis)
        if plot_reward_line:
            r_means, r_stds = _collect_rewards_for_items(items_sorted)
            idx = np.arange(len(cm))
            _overlay_reward_line(ax_c, idx, r_means, r_stds, reward_line_color, ylim_reward_line, reward_line_std)

        fig_c.tight_layout()
        # increse the size of the axis ticks
        ax_c.tick_params(axis='both', which='major', labelsize=16)
        path_png = os.path.join(save_dir, f"{plot_name_root}_compression_bar.png")
        path_pdf = os.path.join(save_dir, f"{plot_name_root}_compression_bar.pdf")
        fig_c.savefig(path_png, bbox_inches="tight", dpi=dpi)
        fig_c.savefig(path_pdf, bbox_inches="tight")
        print(f"[INFO] Saved {path_png}")
        print(f"[INFO] Saved {path_pdf}")
    else:
        print("[INFO] No compression data to plot.")

    # ---------------- Lipschitz ----------------
    eps_map = {0.001: '001', 0.01: '01', 0.1: '1'}
    if lipschitz_eps not in eps_map:
        raise ValueError("--lipschitz_eps must be one of 0.001, 0.01, 0.1")
    tag = eps_map[lipschitz_eps]
    mean_key = f"mean_lipschitz_{tag}"
    std_key  = f"std_lipschitz_{tag}"

    items_sorted = items
    if sort_by == "x":
        items_sorted = sorted(items, key=_xval_key)
    elif sort_by == "lipschitz":
        tmp = []
        for it in items:
            m = it[1].get(mean_key)
            if m is None or (isinstance(m, float) and np.isnan(m)):
                print(f"[WARN] Lipschitz(ε={lipschitz_eps}): missing for '{it[0]}', excluded from sorting.")
                continue
            tmp.append((it, float(m)))
        items_sorted = [t[0] for t in sorted(tmp, key=lambda z: z[1])]

    xs, labels, lm, ls = _collect_series(
        items_sorted,
        x_key=x_axis,
        mean_key=mean_key,
        std_key=std_key,
        label_for_warn=f"Lipschitz(ε={lipschitz_eps})"
    )

    if len(lm) > 0:
        fig_l, ax_l = plt.subplots(figsize=(fig_size, fig_size))
        _bar(ax_l, labels, lm, ls, color='tab:purple', annotate=annotate, bar_width=bar_width, rotation=rotation)
        ax_l.set_ylabel(f"Lipschitz (ε={lipschitz_eps})", fontsize=16)
        x_label = x_labels.get(x_axis, x_axis)
        ax_l.set_xlabel(x_label, fontsize=22)
        if ylim_lipschitz: ax_l.set_ylim(*ylim_lipschitz)
        ax_l.grid(True, axis='y', alpha=0.3, linestyle='--')

        # Reward overlay (hidden axis)
        if plot_reward_line:
            r_means, r_stds = _collect_rewards_for_items(items_sorted)
            idx = np.arange(len(lm))
            _overlay_reward_line(ax_l, idx, r_means, r_stds, reward_line_color, ylim_reward_line, reward_line_std)

        fig_l.tight_layout()
        # increse the size of the axis ticks
        ax_l.tick_params(axis='both', which='major', labelsize=16)
        path_png = os.path.join(save_dir, f"{plot_name_root}_lipschitz_eps{tag}_bar.png")
        path_pdf = os.path.join(save_dir, f"{plot_name_root}_lipschitz_eps{tag}_bar.pdf")
        fig_l.savefig(path_png, bbox_inches="tight", dpi=dpi)
        fig_l.savefig(path_pdf, bbox_inches="tight")
        print(f"[INFO] Saved {path_png}")
        print(f"[INFO] Saved {path_pdf}")
    else:
        print("[INFO] No lipschitz data to plot.")

# --------------------------- CLI ---------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_path", type=str,
                        required=True,
                        help="Directory with subfolders per group_name containing seed_results.json")
    parser.add_argument("--group_names", type=str, nargs='+',
                        default=["PPO_h5_pen-0.1_addpr_dc0.95_gamma0.99",
                                 "PPO_h5_pen-0.5_addpr_dc0.95_gamma0.99",
                                 "PPO_h5_pen-1.0_addpr_dc0.95_gamma0.99",
                                 "PPO_h5_addpr_gamma0.99"])
    parser.add_argument("--x_axis", type=str, default="forecasting_penalty",
                        help="Config key used to label bars on the x-axis")
    parser.add_argument("--lipschitz_eps", type=float, default=0.01, choices=[0.001, 0.01, 0.1])

    parser.add_argument("--fig_size", type=float, default=4.2, help="Square figure size (inches)")
    parser.add_argument("--ylim_compression", type=float, nargs=2, default=[0, 1.1])
    parser.add_argument("--ylim_lipschitz", type=float, nargs=2, default=[0, 7])
    parser.add_argument("--annotate", action="store_true", help="Annotate bars with values")
    parser.add_argument("--sort_by", type=str, default="x", choices=["x", "compression", "lipschitz"],
                        help="Sort bars by x value or by the selected metric")
    parser.add_argument("--rotation", type=int, default=0, help="X tick label rotation (degrees)")
    parser.add_argument("--bar_width", type=float, default=0.8)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--show", action="store_true")

    # reward overlay options
    parser.add_argument("--plot_reward_line", action="store_true", help="Overlay reward line on bars")
    parser.add_argument("--reward_line_std", action="store_true", help="Draw reward std shading")
    parser.add_argument("--ylim_reward_line", type=float, nargs=2, default=None, help="Hidden reward axis limits")
    parser.add_argument("--reward_line_color", type=str, default="tab:blue")

    args = parser.parse_args()

    create_barplots(
        group_names=args.group_names,
        base_path=args.base_path,
        x_axis=args.x_axis,
        lipschitz_eps=args.lipschitz_eps,
        fig_size=args.fig_size,
        ylim_compression=tuple(args.ylim_compression) if args.ylim_compression else None,
        ylim_lipschitz=tuple(args.ylim_lipschitz) if args.ylim_lipschitz else None,
        annotate=args.annotate,
        sort_by=args.sort_by,
        rotation=args.rotation,
        bar_width=args.bar_width,
        dpi=args.dpi,
        show=args.show,
        plot_reward_line=args.plot_reward_line,
        reward_line_std=args.reward_line_std,
        ylim_reward_line=tuple(args.ylim_reward_line) if args.ylim_reward_line else None,
        reward_line_color=args.reward_line_color,
    )


"""
loss
"forl_loss/groupname_results"
    parser.add_argument("--group_names", type=str, nargs='+',
                        default=["PPO_h5_w0.5_addpr_gamma0.99",
                                 "PPO_h5_w10_addpr_gamma0.99",
                                 "PPO_h5_w100_addpr_gamma0.99",
                                 "PPO_h5_addpr_gamma0.99"])

pen
"forl_pen/groupname_results"
    parser.add_argument("--group_names", type=str, nargs='+',
                        default=["PPO_h5_pen-0.1_addpr_dc0.95_gamma0.99",
                                 "PPO_h5_pen-0.5_addpr_dc0.95_gamma0.99",
                                 "PPO_h5_pen-1.0_addpr_dc0.95_gamma0.99",
                                 "PPO_h5_addpr_gamma0.99"])

terl
"terl/groupname_results"
    parser.add_argument("--group_names", type=str, nargs='+',
                        default=["PPO_a0",
                                 "PPO_a0.25",
                                 "PPO_a0.5",
                                 "PPO_a0.6""]
                                 """