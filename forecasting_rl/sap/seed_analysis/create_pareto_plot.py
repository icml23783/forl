"""
This script creates a plot of the rewards and and forecasting for specified group name resutls.
The plot also shows the +/- 1 std of the mean for the rewards and forecasting accuracies as shaded areas.
"""

import argparse
import os
import json
import matplotlib.pyplot as plt
import numpy as np

def load_results(group_names: list[str], base_dir: str = "forl/seed_analysis/groupname_results"):
    results = {}
    for group_name in group_names:
        with open(os.path.join(base_dir, group_name, 'seed_results.json'), 'r') as f:
            results[group_name] = json.load(f)
        first_run = results[group_name]['runs'][0]
        with open(os.path.join(first_run, 'config.json'), 'r') as f:
            config = json.load(f)
            results[group_name]['config'] = config
    return results

def extract_x_axis(results: dict, x_axis: str):
    for group_name in results:
        results[group_name]['x_axis'] = results[group_name]['config'][x_axis]
    return results


def create_pareto_plot(group_names: list[str], x_axis: str = "forecasting_penalty",
                       save_dir: str = "forl/seed_analysis/groupname_results",
                       name: str | None = None, show: bool = False):
    """
    Create a Pareto-style plot with mean reward (left y-axis) and
    complete-forecasting metric (right y-axis), each with a shaded std band.

    Args:
        group_names: experiment group names to load.
        x_axis: key to extract x values from results (e.g., 'forecasting_penalty').
        save_dir: optional path to save the figure. Defaults to f"forl/seed_analysis/groupname_results".
        name: optional name to save the figure. Defaults to the first group name.
        show: whether to call plt.show() at the end.
    Returns:
        fig, (ax_left, ax_right)
    """
    # Load & organize
    results = load_results(group_names)
    results = extract_x_axis(results, x_axis)
    items = sorted(results.items(), key=lambda kv: kv[1]['x_axis'])

    # Convert to arrays
    x = np.array([v['x_axis'] for _, v in items], dtype=float)
    r_mean = np.array([v['mean_rewards'] for _, v in items], dtype=float)
    r_std  = np.array([v['std_rewards'] for _, v in items], dtype=float)
    f_mean = np.array([v['mean_complete_forecasting'] for _, v in items], dtype=float)
    f_std  = np.array([v['std_complete_forecasting'] for _, v in items], dtype=float)

    # Figure & axes (dual y)
    fig, ax_left = plt.subplots(figsize=(7.5, 4.5))
    ax_right = ax_left.twinx()

    # Left axis: rewards
    (l1,) = ax_left.plot(x, r_mean, marker='o', label="Mean Reward")
    ax_left.fill_between(x, r_mean - r_std, r_mean + r_std, alpha=0.2)

    # Right axis: forecasting
    (l2,) = ax_right.plot(x, f_mean, marker='s', linestyle='--', label="Complete Forecasting")
    ax_right.fill_between(x, f_mean - f_std, f_mean + f_std, alpha=0.2)

    # Labels & styling
    ax_left.set_xlabel(x_axis)
    ax_left.set_ylabel("Reward")
    ax_right.set_ylabel("Complete Forecasting")

    ax_left.grid(True, alpha=0.3, linestyle='--')

    # Combined legend
    lines = [l1, l2]
    labels = [l.get_label() for l in lines]
    ax_left.legend(lines, labels, loc="best")

    fig.tight_layout()
    name = f"{name}_pareto_plot_{x_axis}" if name is not None else f"pareto_plot_{x_axis}"
    fig.savefig(os.path.join(save_dir, f"{name}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(save_dir, f"{name}.png"), bbox_inches="tight")
    print(f"Saved figure to {os.path.join(save_dir, f'{name}.pdf')}")
    if show:
        plt.show()

    return fig, (ax_left, ax_right)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--group_names", type=str, nargs='+',
                        default=["PPO_h2_pen-0.1_w0_directaddpr_d0_dc0.95_0821",
                                 "PPO_h2_pen-0.5_w0_directaddpr_d0_dc0.95_0821",
                                 "PPO_h2_pen-2_w0_directaddpr_d0_dc0.95_0821",
                                 ])
    parser.add_argument("--x_axis", type=str, default="forecasting_penalty")
    args = parser.parse_args()

    create_pareto_plot(args.group_names, x_axis=args.x_axis)