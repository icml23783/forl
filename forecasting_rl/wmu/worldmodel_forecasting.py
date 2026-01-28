import argparse
import torch
import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO, A2C
from collections import deque
import os
import random
import sys
from typing import Optional, List

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wmu.models import RNNWorldModel, TransformerWorldModel
from common.utils import create_environment
import json
from wmu.worldmodel_utils import load_wmu
from forecasting_rl.forl.utils import make_prediction_env


def set_global_seed(seed: int):
    """Seed Python, NumPy, PyTorch (CPU & GPU)."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class WorldmodelForecaster:
    def __init__(
        self,
        worldmodel,
        agent: PPO,
        horizon: int,
        seq_len: int,
        device: torch.device,
        forecast_horizon: int,
    ):
        """
        Args:
            worldmodel: TransformerWorldModel instance
            agent: Trained RL agent (e.g., PPO)
            horizon: Forecast horizon in steps
            seq_len: Sequence length for world model inputs
            device: Torch device (cpu or cuda)
        """
        self.worldmodel = worldmodel
        self.agent = agent
        self.horizon = horizon
        self.seq_len = seq_len
        self.device = device

        self.history_obs: List[torch.Tensor] = []
        self.history_acts: List[torch.Tensor] = []

        # We treat the agent as forecasting-capable when forecast_horizon > 1,
        # but the code remains compatible with forecast_horizon = 1.
        self.forecasting_agent = True
        self.forecast_horizon = forecast_horizon

        # Continuous vs discrete action space
        self.continuous_actions = isinstance(self.agent.action_space, gym.spaces.Box)

    def initialize_episode(self, current_obs) -> None:
        """Initialize the episode."""
        # unwrap base obs if dict
        if isinstance(current_obs, dict):
            base_obs = current_obs["base_observation"]
        else:
            base_obs = current_obs

        base_obs_t = torch.from_numpy(base_obs).float()
        self.history_obs = [base_obs_t for _ in range(self.seq_len)]

        # Initialise actions with zeros of a reasonable shape.
        # For Highway this will typically be 2D actions; hard-coded [0, 0] was already used.
        if self.continuous_actions:
            # Use base action dim (full action space / forecast_horizon),
            # since history stores only the executed action, not the full FoRL vector.
            act_dim = self.agent.action_space.shape[0] // self.forecast_horizon
            zero_action = torch.zeros(act_dim, dtype=torch.float32)
        else:
            zero_action = torch.tensor(0, dtype=torch.long)
        self.history_acts = [zero_action.clone() for _ in range(self.seq_len)]

    def update_history(self, obs, act) -> None:
        """Update the stored observation and action history."""
        if isinstance(obs, dict):
            obs = obs["base_observation"]

        obs_t = torch.from_numpy(obs).float()
        self.history_obs.append(obs_t)

        # act can be scalar or vector, np or list; convert appropriately
        if self.continuous_actions:
            act_arr = np.asarray(act, dtype=np.float32)
            act_t = torch.from_numpy(act_arr).float().squeeze()
        else:
            act_arr = np.asarray(act)
            act_t = torch.from_numpy(act_arr).long().squeeze()

        self.history_acts.append(act_t)

    def get_forecasted_actions(self, current_obs):
        """
        Forecasts future actions using the world model and RL agent.

        Args:
            current_obs: Current environment observation (np array or dict)

        Returns:
            List of predicted EXECUTED actions over the forecast horizon (length = self.horizon)
        """
        # --- 1) Get current executed action and initial forecast tail from the agent ---
        if self.forecasting_agent:
            # Agent expects the full FoRL observation dict
            full_action, _ = self.agent.predict(current_obs, deterministic=True)

            if isinstance(self.agent.action_space, gym.spaces.Box):
                # Continuous FoRL case: action is concatenated [a_t, a_{t+1}, ..., a_{t+L-1}]
                num_actions = self.agent.action_space.shape[0] // self.forecast_horizon
                act = full_action[:num_actions]          # executed at current step
                forecast_act = full_action.reshape(self.forecast_horizon, -1)[1:]
            else:
                # Fallback: treat entire action as executed (no explicit tail handling)
                act = full_action
                forecast_act = None

            # For history, we store only the base observation
            if isinstance(current_obs, dict):
                base_obs = current_obs["base_observation"]
            else:
                base_obs = current_obs
        else:
            # Non-forecasting agent: flatten obs if needed
            base_obs = current_obs if not isinstance(current_obs, dict) else current_obs["base_observation"]
            if self.agent.observation_space.shape != base_obs.shape:
                obs_for_agent = base_obs.reshape(-1, *self.agent.observation_space.shape)
            else:
                obs_for_agent = base_obs
            act, _ = self.agent.predict(obs_for_agent, deterministic=True)
            forecast_act = None

        # Update real-history with current executed action
        self.update_history(base_obs, act)

        # Copy histories for virtual rollouts
        predicted_actions = []
        virtual_history_obs = self.history_obs.copy()
        virtual_history_acts = self.history_acts.copy()

        # --- 2) Roll out in the learned world model ---
        for _ in range(self.horizon):
            # Flatten obs if needed (for image-like obs)
            for i, o in enumerate(virtual_history_obs):
                if o.ndim == 3:
                    virtual_history_obs[i] = o.flatten(start_dim=1).squeeze(0)

            s_seq = torch.stack(virtual_history_obs[-self.seq_len:]).unsqueeze(0).to(self.device)
            a_seq = torch.stack(virtual_history_acts[-self.seq_len:]).unsqueeze(0).to(self.device)

            with torch.no_grad():
                s_pred_seq, _ = self.worldmodel(s_seq, a_seq)
            next_pred = s_pred_seq.squeeze(0).cpu().numpy()

            # Build FoRL-style observation dict if needed (i.e., add future action predictions)
            obs_for_agent = next_pred
            if self.forecasting_agent and not isinstance(next_pred, dict):
                obs_dict = {"base_observation": next_pred}
                if forecast_act is not None:
                    for i in range(1, len(forecast_act) + 1):
                        obs_dict[f"observation_{i}"] = np.array([forecast_act[i - 1]])
                obs_for_agent = obs_dict

            # Query agent on predicted next state
            act_pred_full, _ = self.agent.predict(obs_for_agent, deterministic=True)
            if self.forecasting_agent and isinstance(self.agent.action_space, gym.spaces.Box):
                act_pred_full = act_pred_full.squeeze()
                act_pred_full = act_pred_full.reshape(self.forecast_horizon, -1)
                act_pred = act_pred_full[0]
                forecast_act = act_pred_full[1:]   # tail for the *next* simulated step
            else:
                act_pred = act_pred_full

            predicted_actions.append(act_pred)

            # Update virtual histories with predicted state and executed action
            if isinstance(obs_for_agent, dict):
                next_base_obs = obs_for_agent["base_observation"]
            else:
                next_base_obs = obs_for_agent

            virtual_history_obs.append(torch.from_numpy(next_base_obs).float())

            if self.continuous_actions:
                act_tensor = torch.from_numpy(np.asarray(act_pred, dtype=np.float32)).float().squeeze()
            else:
                act_tensor = torch.from_numpy(np.asarray(act_pred).flatten()).long().squeeze()
            virtual_history_acts.append(act_tensor)

        return predicted_actions


def worldmodel_forecasting(
    worldmodel_path: str,
    num_episodes: int,
    horizon: int,
    seed: int,
    env_id: Optional[str] = None,
    agent_path: Optional[str] = None,
    forecast_horizon: int = 1,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # set the seed
    set_global_seed(seed)

    # load the agent config to resolve env and FoRL settings
    agent_config_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(worldmodel_path))),
        "config.json",
    )
    with open(agent_config_path, "r") as f:
        agent_config = json.load(f)

    if env_id is None:
        env_id = agent_config["env_id"]
    if agent_path is None:
        agent_path = os.path.join(os.path.dirname(os.path.dirname(worldmodel_path)))

    # load the environment
    if "forecast_horizon" in agent_config and agent_config["forecast_horizon"] is not None:
        env = make_prediction_env(**agent_config, test=True, record_video=False)
        obs_dim = env.observation_space["base_observation"].shape[0]
        num_actions = env.action_space._shape[0]
    else:
        env = create_environment(env_id)
        obs_dim = env.observation_space.shape[0]
        num_actions = 1

    # load world model
    worldmodel, cfg, training_meta = load_wmu(worldmodel_path)
    worldmodel.eval()
    seq_len = cfg["seq_len"]

    # load the RL agent
    try:
        try:
            agent = PPO.load(os.path.join(agent_path, "best_model.zip"))
        except Exception:
            agent = PPO.load(os.path.join(os.path.dirname(agent_path), "best_model.zip"))
    except Exception:
        try:
            agent = A2C.load(os.path.join(agent_path, "best_model.zip"))
        except Exception:
            agent = A2C.load(os.path.join(os.path.dirname(agent_path), "best_model.zip"))

    # Is this a continuous-action environment?
    is_continuous = isinstance(agent.action_space, gym.spaces.Box)

    # initialise the forecaster
    forecaster = WorldmodelForecaster(
        worldmodel, agent, horizon, seq_len, device, forecast_horizon=forecast_horizon
    )

    # Collect metrics over *all* episodes
    individual_forecasting_results = {h: [] for h in range(horizon)}
    complete_forecasting_result = []

    for ep in range(1, num_episodes + 1):
        step_counter = 0
        episode_reward = 0.0

        # Reset env and history buffers
        current_obs, _ = env.reset(seed=seed + ep)
        env.action_space.seed(seed + ep)

        forecaster.initialize_episode(current_obs)

        episode_information = {
            "actions": {},
            "rewards": {},
            "forecasts": {},
            "episode_reward": 0.0,
        }
        done = False
        truncated = False

        while not (done or truncated):
            # --- 1) Get world-model-based forecasts from the *current* state ---
            episode_information["forecasts"][step_counter] = forecaster.get_forecasted_actions(current_obs)

            # --- 2) Prepare obs for the agent ---
            obs_for_agent = current_obs
            if not isinstance(obs_for_agent, dict):
                if agent.observation_space.shape != obs_for_agent.shape:
                    obs_for_agent = obs_for_agent.reshape(-1, *agent.observation_space.shape)

            # --- 3) Agent picks action ---
            full_action, _ = agent.predict(obs_for_agent, deterministic=True)

            # FoRL (forecasting) agent: split executed vs. forecast tail
            if "forecast_horizon" in agent_config and agent_config["forecast_horizon"] is not None:
                if isinstance(agent.action_space, gym.spaces.Box):
                    base_dim = agent.action_space.shape[0] // forecast_horizon
                    executed_action = full_action[:base_dim]   # this is what is actually executed
                else:
                    # Fallback for non-Box action spaces
                    executed_action = full_action
                env_action = full_action  # env expects the full FoRL action vector
            else:
                # Non-forecasting agent
                if isinstance(agent.action_space, gym.spaces.Discrete):
                    executed_action = int(full_action)
                    env_action = int(full_action)
                else:
                    executed_action = full_action
                    env_action = full_action

            episode_information["actions"][step_counter] = executed_action

            # --- 4) Step env ---
            current_obs, reward, done, truncated, info = env.step(env_action)
            episode_information["rewards"][step_counter] = reward
            episode_reward += reward
            step_counter += 1

        # --- 5) Evaluate forecasting quality over this episode ---
        for step in episode_information["forecasts"].keys():
            # For the "complete" metric we accumulate per-step error / correctness across horizons
            if is_continuous:
                seq_error = 0.0
            else:
                all_true = True

            for h in range(horizon):
                # ensure there is a ground-truth action at t + h + 1
                if step + h + 1 not in episode_information["actions"]:
                    continue

                pred = episode_information["forecasts"][step][h]
                true = episode_information["actions"][step + h + 1]

                if is_continuous:
                    pred_arr = np.asarray(pred, dtype=np.float32)
                    true_arr = np.asarray(true, dtype=np.float32)
                    err = float(np.linalg.norm(pred_arr - true_arr))
                    individual_forecasting_results[h].append(err)
                    seq_error += err
                else:
                    # Discrete / MultiDiscrete equality
                    pred_arr = np.asarray(pred)
                    true_arr = np.asarray(true)
                    if pred_arr.shape != true_arr.shape:
                        # best-effort: flatten and compare scalar
                        pred_val = int(np.ravel(pred_arr)[0])
                        true_val = int(np.ravel(true_arr)[0])
                        current_true = pred_val == true_val
                    else:
                        current_true = bool(np.all(pred_arr == true_arr))

                    individual_forecasting_results[h].append(current_true)
                    if not current_true:
                        all_true = False

            # Store per-step "complete" metric
            if is_continuous:
                # sum of L2 errors over horizons for this starting step
                complete_forecasting_result.append(seq_error)
            else:
                complete_forecasting_result.append(all_true)

    # --- 6) Aggregate metrics over all episodes ---
    if is_continuous:
        # For continuous actions: mean L2 error per horizon
        avg_forecasting_accuracies = {
            h: float(np.mean(individual_forecasting_results[h]))
            if len(individual_forecasting_results[h]) > 0
            else float("nan")
            for h in range(horizon)
        }
        avg_complete_forecasting_result = (
            float(np.mean(complete_forecasting_result)) if len(complete_forecasting_result) > 0 else float("nan")
        )
    else:
        # For discrete actions: mean accuracy per horizon
        avg_forecasting_accuracies = {
            h: float(np.mean(individual_forecasting_results[h]))
            if len(individual_forecasting_results[h]) > 0
            else float("nan")
            for h in range(horizon)
        }
        avg_complete_forecasting_result = (
            float(np.mean(complete_forecasting_result)) if len(complete_forecasting_result) > 0 else float("nan")
        )

    return avg_forecasting_accuracies, avg_complete_forecasting_result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--wmu_path",
        type=str,
        required=False,
        help="Path to the worldmodel",
        default="forl/training/Hopper-v5/PPO_h2_addpr_gamma0.99_seed0/wmu/transformer_seq10/best_model.ckpt",
    )
    parser.add_argument("--num_episodes", type=int, required=False, help="Number of episodes", default=10)
    parser.add_argument("--horizon", type=int, required=False, help="Horizon", default=5)
    parser.add_argument("--seed", type=int, required=False, help="Seed", default=42)
    args = parser.parse_args()

    avg_forecasting_accuracies, avg_complete_forecasting_result = worldmodel_forecasting(
        args.wmu_path,
        args.num_episodes,
        args.horizon,
        args.seed,
    )
    print("Per-horizon metric:", avg_forecasting_accuracies)
    print("Complete metric:", avg_complete_forecasting_result)
