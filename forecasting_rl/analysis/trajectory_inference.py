import argparse
import gymnasium as gym
import numpy as np
import random
import os
import torch
import copy
from stable_baselines3 import PPO
import json
from gymnasium.wrappers import RecordVideo
from typing import Dict, Optional, List, Tuple
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from forecasting_rl.forl.utils import make_prediction_env
from tqdm import tqdm
import shutil
# world model imports
from wmu.worldmodel_utils import load_wmu
from sap.models import load_predictor
import imageio.v3 as iio
import glob
from PIL import Image

CMAP = {0: 'red', 1: 'blue', 2: 'green', 3: 'orange', 4: 'purple', 5: 'orange', 6: 'brown', 7: 'pink', 8: 'gray', 9: 'black'}

def encode_video_with_imageio(frames_dir: str, out_path: str, fps: int = 10):
    files = sorted(glob.glob(os.path.join(frames_dir, "frame_*.png")))
    if not files:
        raise FileNotFoundError(f"No frames found in {frames_dir}")
    imgs = []
    for f in files:
        a = iio.imread(f)
        if a.ndim == 2: a = np.stack([a]*3, axis=-1)
        if a.ndim == 3 and a.shape[2] == 4: a = a[..., :3]
        imgs.append(a)
    # ensure equal size
    H, W = imgs[0].shape[:2]
    imgs = [a if a.shape[:2]==(H,W) else
            np.array(Image.fromarray(a).resize((W,H), Image.BILINEAR)) for a in imgs]
    stack = np.stack(imgs, axis=0)  # (T,H,W,3)
    iio.imwrite(out_path, stack, fps=fps)

def _xy_from_hist(hist):
    # works for dict-observation and flat obs
    first = next(iter(hist.values()))
    if isinstance(first['obs'], dict):
        xy = [h['obs']['base_observation'][0:2] for h in hist.values()]
    else:
        xy = [h['obs'][0:2] for h in hist.values()]
    # ensure python lists
    xy = [x.tolist() if hasattr(x, "tolist") else x for x in xy]
    xs = [p[0] for p in xy]; ys = [p[1] for p in xy]
    # actions as python ints
    acts = []
    for h in hist.values():
        a = h['action']
        if hasattr(a, "tolist"):
            a = a.tolist()
        if isinstance(a, list):
            a = a[0]
        acts.append(int(a))
    return xs, ys, acts

def visualize_trajectory(hist, base_path: str, plot_actions: bool=True, title: Optional[str]=None, 
                         ax: Optional[plt.Axes]=None, label: Optional[str]=None, line_kwargs: dict=None):
    xs, ys, acts = _xy_from_hist(hist)
    if ax is None:
        fig, ax = plt.subplots(figsize=(10,10))
    else:
        fig = ax.figure
    line_kwargs = line_kwargs or {}
    ax.plot(xs, ys, **line_kwargs, label=label)

    if plot_actions:
        # action-colored dots
        for i, (x, y) in enumerate(zip(xs, ys)):
            ax.scatter(x, y, s=12, color=CMAP.get(acts[i], 'black'))

    ax.set_xlabel("x position"); ax.set_ylabel("y position")
    ax.set_xlim(-1, 1); ax.set_ylim(0, 2)
    if title and label is None:  # only save if standalone
        ax.set_title(title)
        fig.savefig(os.path.join(base_path, f'{title}.png'), dpi=150, bbox_inches='tight')
        plt.close(fig)
    return fig, ax

def visualize_trajectories(trajectories: List[Tuple[str, dict]], base_path: str, title: str,
                           plot_actions: bool=True, styles: Optional[List[dict]]=None, save_path: Optional[str]=None):
    """
    trajectories: list of (label, hist_dict) where hist_dict is like your gt_hist/pred_hist.
    styles: optional list of dicts passed to ax.plot for each trajectory (e.g., {'linewidth':2, 'alpha':0.9})
    """
    fig, ax = plt.subplots(figsize=(10,10))
    if styles is None:
        styles = [{} for _ in trajectories]
    for (label, hist), style in zip(trajectories, styles):
        visualize_trajectory(hist, base_path, plot_actions=plot_actions, title=None, ax=ax, label=label, line_kwargs=style)
    ax.legend(loc="best")
    ax.set_title(title)
    if save_path:
        fig.savefig(save_path, dpi=800, bbox_inches='tight')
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

def run_till_step(env: gym.Env, agent:PPO, target_step: int, seed: int):
    obs, info = env.reset(seed=seed)
    step = 0
    hist = {}
    while True:
        action = agent.predict(obs, deterministic=True)[0]
        next_obs, reward, done, info, _ = env.step(action)
        hist[step] = {'obs': obs, 'action': action, 'reward': reward, 'done': done, 'info': info}
        obs = next_obs
        if step == target_step:
            return env  # return the env at the current state
        if done:
            raise ValueError(f"Environment terminated at step {step} this should not happen in this function")

def play_default(env: gym.Env, agent:PPO, seed: int, agent_is_forecasting: bool=False):
    obs, info = env.reset(seed=seed)
    step = 0
    hist = {}
    while True:
        action = agent.predict(obs, deterministic=True)[0]
        next_obs, reward, done, info, _ = env.step(action)
        hist[step] = {'obs': obs, 'action': action, 'reward': reward, 'done': done, 'info': info}
        obs = next_obs
        if done:
            break
        step += 1
    env.close()
    return hist

def trajectory_look_ahead(agent_path: str, seed: int, wmu_path: str, external_forecaster_path: str,
                          gt_only_png: bool = False, gt_png_filename: str = "gt_trajectory.png"):
    base_path = os.path.dirname(agent_path)
    os.makedirs(base_path, exist_ok=True)

    # get the environment
    config_path = os.path.join(os.path.dirname(agent_path), 'config.json')
    with open(config_path, 'r') as f:
        config = json.load(f)
    env_id = config['env_id']

    # Decide env type (prediction env vs standard)
    if 'forecast_horizon' in config:
        agent_is_forecasting = True
        env = make_prediction_env(
            env_id=env_id,
            forecast_horizon=config['forecast_horizon'],
            direct_penalty=config['direct_penalty'],
            forecasting_penalty=config['forecasting_penalty'],
            forecasting_penalty_decay=config['forecasting_penalty_decay'],
            add_predictions_to_state=config['add_predictions_to_state'],
            forecasting_penalty_delay=config['forecasting_penalty_delay'],
            seed=seed,
            test=True,
            tls_env_generator=None,
            experiment_dir=None,
            record_video=False  # no need when gt_only_png
        )
    else:
        agent_is_forecasting = False
        env = gym.make(env_id, render_mode="rgb_array")

    # If we are going to render a video later, wrap with RecordVideo; otherwise skip
    wrap_for_video = not gt_only_png
    if wrap_for_video:
        env = RecordVideo(env, video_folder=os.path.join(base_path, 'trajectory_videos'),
                          episode_trigger=lambda episode_id: True)

    # load the agent
    agent = PPO.load(agent_path, device='cpu')

    # run one full episode to collect GT history
    gt_hist = play_default(env, agent, seed, agent_is_forecasting=agent_is_forecasting)

    # --- Early exit path: only save GT hist + PNG ---
    if gt_only_png:
        # 2) save single PNG
        gt_png_path = os.path.join(base_path, gt_png_filename)
        visualize_trajectories(
            trajectories=[("Ground Truth", gt_hist)],
            base_path=base_path,
            title="Ground-Truth Trajectory",
            plot_actions=True,
            styles=[{"linewidth": 0.5}],
            save_path=gt_png_path
        )
        print(f"[OK] Saved GT PNG to {gt_png_path}")
        return

    # ---------- The rest is the original overlay + video pipeline ----------
    # create the trained world model
    full_wmu_path = os.path.join(os.path.dirname(agent_path), 'wmu', wmu_path)
    full_external_forecaster_path = os.path.join(os.path.dirname(agent_path), 'sap', external_forecaster_path)
    wmu, wmu_cfg, training_meta = load_wmu(os.path.join(full_wmu_path, 'best_model.ckpt'))
    wmu.to('cuda')
    wmu.eval()

    # load the external supervised forecaster
    supervised_forecaster, supervised_forecaster_cfg, training_meta = load_predictor(os.path.join(full_external_forecaster_path, 'predictor_best.ckpt'))
    supervised_forecaster.to('cuda')
    supervised_forecaster.eval()
    horizon = supervised_forecaster_cfg['horizon']

    # iterate over the steps and predict the trajectory
    frames_dir = os.path.join(base_path, "traj_frames")
    os.makedirs(frames_dir, exist_ok=True)
    for env_step in tqdm(gt_hist.keys()):
        if env_step < wmu_cfg['seq_len'] or env_step < supervised_forecaster_cfg['seq_len']:
            continue
        pred_observations = []
        # predict the next actions with the external forecaster
        s_seq = [torch.from_numpy(gt_hist[env_step-supervised_forecaster_cfg['seq_len']+i]['obs']) for i in range(supervised_forecaster_cfg['seq_len'])]
        a_seq = [torch.from_numpy(gt_hist[env_step-supervised_forecaster_cfg['seq_len']+i]['action']) for i in range(supervised_forecaster_cfg['seq_len'])]
        s_seq = torch.stack(s_seq).unsqueeze(0).to('cuda')
        a_seq = torch.stack(a_seq).unsqueeze(0).to('cuda')
        pred_actions = supervised_forecaster(s_seq, a_seq)[1]
        pred_actions = pred_actions.squeeze().detach().cpu().numpy().tolist()

        s_seq = [torch.from_numpy(gt_hist[env_step-wmu_cfg['seq_len']+i]['obs']) for i in range(wmu_cfg['seq_len'])]
        a_seq = [torch.from_numpy(gt_hist[env_step-wmu_cfg['seq_len']+i]['action']) for i in range(wmu_cfg['seq_len'])]
        s_seq = torch.stack(s_seq).unsqueeze(0).to('cuda')
        a_seq = torch.stack(a_seq).unsqueeze(0).to('cuda')
        pred_observation = wmu(s_seq, a_seq)[0]
        pred_observation = pred_observation.detach().cpu().numpy()
        pred_observations.append(pred_observation)
        for look_ahead_step in range(len(pred_actions)):
            s_seq = torch.cat([s_seq, torch.tensor(pred_observation).unsqueeze(0).to('cuda')], dim=1)
            a_seq = torch.cat([a_seq, torch.tensor(pred_actions[look_ahead_step]).unsqueeze(0).unsqueeze(0).to('cuda')], dim=1)
            pred_observation = wmu(s_seq[-wmu_cfg['seq_len']:], a_seq[-wmu_cfg['seq_len']:])[0]
            pred_observation = pred_observation.detach().cpu().numpy()
            pred_observations.append(pred_observation)
        pred_observations = [o.tolist()[0] for o in pred_observations][:horizon]

        current_gt_hist = {k: v for k, v in gt_hist.items() if k <= env_step+horizon}
        current_pred_hist = {k: {'obs': pred_observations[k], 'action': pred_actions[k]} for k in range(horizon)}

        frame_path = os.path.join(frames_dir, f"frame_{env_step:06d}.png")
        visualize_trajectories(
            trajectories=[
                ("Ground Truth", current_gt_hist),
                (f"Pred@t{env_step}", current_pred_hist),
            ],
            base_path=base_path,
            title=f"traj_overlay_t{env_step}",
            plot_actions=True,
            styles=[{"linewidth":2.0}, {"linewidth":2.0, "linestyle":"--"}],
            save_path=frame_path
        )
    video_path = os.path.join(base_path, "trajectory_overlays.mp4")
    encode_video_with_imageio(frames_dir, video_path, fps=10)

    # remove the frames directory
    shutil.rmtree(frames_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # "PPO_h2_addpr_gamma0.99_seed43/final.zip
    parser.add_argument("--trained_agent_path", type=str, default=None)
    parser.add_argument("--wmu_path", type=str, default="transformer_seq10")
    parser.add_argument("--external_forecaster_path", type=str, default="horizon4_seq1_usesimFalse_MLP")
    parser.add_argument("--seed", type=int, default=42, help="Seed for the inference")
    parser.add_argument("--gt_only_png", type=bool, default=True, help="Only save full GT trajectory (gt_hist.json + PNG), skip forecasting/video")
    parser.add_argument("--gt_png_filename", type=str, default="gt_trajectory.png", help="Filename for the saved GT PNG")
    args = parser.parse_args()

    trajectory_look_ahead(
        args.trained_agent_path,
        args.seed,
        args.wmu_path,
        args.external_forecaster_path,
        gt_only_png=args.gt_only_png,
        gt_png_filename=args.gt_png_filename
    )
