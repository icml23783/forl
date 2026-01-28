import argparse
import gymnasium as gym
import numpy as np
import os
import json
from stable_baselines3 import PPO
from typing import Dict, Optional, List, Tuple
import matplotlib.pyplot as plt
from matplotlib.cm import get_cmap
import sys

# add project root for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from forecasting_rl.forl.utils import make_prediction_env

CMAP_DISCRETE = {
    0: 'red', 1: 'blue', 2: 'green', 3: 'orange', 4: 'purple',
    5: 'orange', 6: 'brown', 7: 'pink', 8: 'gray', 9: 'black'
}


# ---------- Helper functions ----------

def _xy_from_hist(hist: Dict[int, dict]):
    """
    Extract x,y positions and actions from a trajectory history.
    Works for both dict observations and flat obs.

    Returns:
        xs, ys, acts
        where acts is a Python list of actions (can be scalars or lists/arrays).
    """
    first = next(iter(hist.values()))
    # obs[0:2] are assumed x,y
    if isinstance(first["obs"], dict):
        xy = [h["obs"]["base_observation"][0:2] for h in hist.values()]
    else:
        xy = [h["obs"][0:2] for h in hist.values()]

    xy = [x.tolist() if hasattr(x, "tolist") else x for x in xy]
    xs = [p[0] for p in xy]
    ys = [p[1] for p in xy]

    acts = []
    for h in hist.values():
        a = h["action"]
        if hasattr(a, "tolist"):
            a = a.tolist()
        acts.append(a)
    return xs, ys, acts


def _extract_action_scalar_list(acts: List, action_index: int = 0) -> np.ndarray:
    """
    Convert arbitrary action representations (scalars, lists, arrays)
    into a list of scalars by taking the given action_index if needed.

    For continuous actions, this picks action[action_index].
    For discrete actions, this just returns the scalar action value.
    """
    out = []
    for a in acts:
        arr = np.array(a)
        if arr.ndim == 0:
            # scalar action
            out.append(float(arr))
        else:
            flat = arr.ravel()
            idx = min(max(action_index, 0), flat.shape[0] - 1)
            out.append(float(flat[idx]))
    return np.array(out, dtype=np.float32)


def visualize_trajectory(
    hist: Dict[int, dict],
    base_path: str,
    plot_actions: bool = True,
    title: Optional[str] = None,
    ax: Optional[plt.Axes] = None,
    label: Optional[str] = None,
    line_kwargs: dict = None,
    action_mode: str = "auto",
    action_index: int = 0,
):
    """
    Plot a single trajectory.

    action_mode:
        - "discrete": use CMAP_DISCRETE and treat actions as ints
        - "continuous": use a continuous colormap over action[action_index]
        - "auto": (not used in main, but keeps compatibility)
    """
    xs, ys, acts = _xy_from_hist(hist)
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 10))
    else:
        fig = ax.figure
    line_kwargs = line_kwargs or {}

    ax.plot(xs, ys, **line_kwargs, label=label)

    if plot_actions:
        act_vals = _extract_action_scalar_list(acts, action_index=action_index)

        if action_mode == "auto":
            # heuristic: ints -> discrete, else continuous
            if np.allclose(act_vals, np.round(act_vals)):
                mode = "discrete"
            else:
                mode = "continuous"
        else:
            mode = action_mode

        if mode == "discrete":
            for x, y, a in zip(xs, ys, act_vals):
                a_int = int(a)
                ax.scatter(x, y, s=12, color=CMAP_DISCRETE.get(a_int, 'black'))
        else:
            # continuous: color by action value with colormap
            sc = ax.scatter(xs, ys, s=12, c=act_vals, cmap=get_cmap("viridis"))
            cb = fig.colorbar(sc, ax=ax)
            cb.set_label(f"action[{action_index}] (continuous)")

    ax.set_xlabel("x position")
    ax.set_ylabel("y position")
    ax.set_xlim(-1, 1)
    ax.set_ylim(0, 2)

    if title and label is None:  # only save if standalone
        ax.set_title(title)
        fig.savefig(os.path.join(base_path, f"{title}.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)
    return fig, ax


def visualize_trajectories(
    trajectories: List[Tuple[str, Dict[int, dict]]],
    base_path: str,
    title: str,
    plot_actions: bool = True,
    styles: Optional[List[dict]] = None,
    save_path: Optional[str] = None,
    action_mode: str = "auto",
    action_index: int = 0,
):
    """
    trajectories: list of (label, hist_dict).
    styles: optional list of dicts passed to ax.plot for each trajectory.
    action_mode: passed to visualize_trajectory (see above).
    """
    fig, ax = plt.subplots(figsize=(10, 10))
    if styles is None:
        styles = [{} for _ in trajectories]

    for (label, hist), style in zip(trajectories, styles):
        visualize_trajectory(
            hist,
            base_path,
            plot_actions=plot_actions,
            title=None,
            ax=ax,
            label=label,
            line_kwargs=style,
            action_mode=action_mode,
            action_index=action_index,
        )
    ax.legend(loc="best")
    ax.set_title(title)
    if save_path:
        fig.savefig(save_path, dpi=800, bbox_inches="tight")
        plt.close(fig)
        return None, None
    return fig, ax


def _obs_to_list(obs):
    if isinstance(obs, dict):
        out = {}
        for k, v in obs.items():
            out[k] = v.tolist() if hasattr(v, "tolist") else v
        return out
    else:
        return obs.tolist() if hasattr(obs, "tolist") else obs


def save_hist_json(hist: dict, path: str):
    """Serialize hist to JSON (obs/action/reward/done). Drops 'info' or stringifies it."""
    ser = {}
    for k, v in hist.items():
        ser[int(k)] = {
            "obs": _obs_to_list(v["obs"]),
            "action": (v["action"].tolist() if hasattr(v["action"], "tolist") else v["action"]),
            "reward": float(v["reward"]),
            "done": bool(v["done"]),
            # optional: "info": str(v["info"])
        }
    with open(path, "w") as f:
        json.dump(ser, f)


def play_default(env: gym.Env, agent: PPO, seed: int, agent_is_forecasting: bool = False):
    obs, info = env.reset(seed=seed)
    step = 0
    hist = {}
    while True:
        action = agent.predict(obs, deterministic=True)[0]
        next_obs, reward, done, info, _ = env.step(action)
        hist[step] = {"obs": obs, "action": action, "reward": reward, "done": done, "info": info}
        obs = next_obs
        if done:
            break
        step += 1
    env.close()
    return hist


# ---------- Main: GT-only PNG version, supports continuous & discrete actions ----------

def trajectory_look_ahead_gt_only(
    agent_path: str,
    seed: int,
    gt_png_filename: str = "gt_trajectory.png",
    action_index: int = 0,
):
    """
    Run one episode with the trained agent, record the trajectory and
    save:

      - GT trajectory as JSON (gt_hist.json)
      - GT trajectory plot as PNG (gt_png_filename)

    Works for both discrete and continuous action spaces.
    For continuous actions, colors by action[action_index].
    """
    base_path = os.path.dirname(agent_path)
    os.makedirs(base_path, exist_ok=True)

    # Load config to get env_id
    config_path = os.path.join(os.path.dirname(agent_path), "config.json")
    with open(config_path, "r") as f:
        config = json.load(f)
    env_id = config["env_id"]

    # Decide env type (prediction env vs standard)
    if "forecast_horizon" in config:
        agent_is_forecasting = True
        env = make_prediction_env(
            env_id=env_id,
            forecast_horizon=config["forecast_horizon"],
            direct_penalty=config["direct_penalty"],
            forecasting_penalty=config["forecasting_penalty"],
            forecasting_penalty_decay=config["forecasting_penalty_decay"],
            add_predictions_to_state=config["add_predictions_to_state"],
            forecasting_penalty_delay=config["forecasting_penalty_delay"],
            seed=seed,
            test=True,
            tls_env_generator=None,
            experiment_dir=None,
            record_video=False,
        )
    else:
        agent_is_forecasting = False
        env = gym.make(env_id, render_mode="rgb_array")

    # Load the agent
    agent = PPO.load(agent_path, device="cpu")

    # Run one full episode to collect GT history
    gt_hist = play_default(env, agent, seed, agent_is_forecasting=agent_is_forecasting)

    # Save hist as JSON
    gt_json_path = os.path.join(base_path, "gt_hist.json")
    save_hist_json(gt_hist, gt_json_path)
    print(f"[OK] Saved GT hist JSON to {gt_json_path}")

    # Decide action_mode based on env.action_space
    if isinstance(env.action_space, gym.spaces.Discrete):
        action_mode = "discrete"
    else:
        action_mode = "continuous"

    # Save PNG
    gt_png_path = os.path.join(base_path, gt_png_filename)
    visualize_trajectories(
        trajectories=[("Ground Truth", gt_hist)],
        base_path=base_path,
        title="Ground-Truth Trajectory",
        plot_actions=True,
        styles=[{"linewidth": 0.5}],
        save_path=gt_png_path,
        action_mode=action_mode,
        action_index=action_index,
    )
    print(f"[OK] Saved GT PNG to {gt_png_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--trained_agent_path",
        type=str,
        default="forl/training/LunarLanderContinuous-v3/PPO_h5_pen-0.1_addpr_dc0.95_gamma0.99_seed0/best_model.zip",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed for the inference",
    )
    parser.add_argument(
        "--gt_png_filename",
        type=str,
        default="gt_trajectory.png",
        help="Filename for the saved GT PNG",
    )
    parser.add_argument(
        "--action_index",
        type=int,
        default=1,
        help="Which continuous action dimension to visualize (0-based). "
             "Ignored for discrete action spaces.",
    )
    args = parser.parse_args()

    trajectory_look_ahead_gt_only(
        args.trained_agent_path,
        args.seed,
        gt_png_filename=args.gt_png_filename,
        action_index=args.action_index,
    )
