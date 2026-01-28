import argparse
import torch
import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from models import ActionPredictionTransformer
from collections import deque
import os
import random
import json
from common.utils import create_environment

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

def get_sap_action(supervised_model: ActionPredictionTransformer, agent: PPO, current_obs: torch.Tensor, history_obs: list[torch.Tensor], history_acts: list[torch.Tensor], horizon: int, seq_len: int, device: torch.device) -> list[int]:
        action = agent.predict(current_obs, deterministic=True)[0]
        history_acts.append(torch.from_numpy(np.array([action])).int())

        # Forecast horizon steps using the supervised model
        s_seq = torch.stack(history_obs[-seq_len:]).unsqueeze(0).to(device)  # (1, L, obs_dim)
        a_seq = torch.tensor(history_acts[-seq_len:]).unsqueeze(0).to(device)  # (1, L)
        with torch.no_grad():
            logits, actions = supervised_model(s_seq, a_seq)
        pred_actions = actions.squeeze(0).cpu().numpy()
        action = np.concatenate([np.array([action]), pred_actions])
        return action

def sap(
    supervised_model_path: str,
    agent_path: str,
    env_id: str, 
    num_episodes: int,
    seed: int
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # set the seed
    set_global_seed(seed)

    # load the environment
    env = create_environment(env_id)
    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n


    # load the worldmodel
    config_path = os.path.join(os.path.dirname(supervised_model_path), 'config.json')
    with open(config_path, 'r') as f:
        config = json.load(f)
    seq_len = config['seq_len']
    horizon = config['horizon'] + 1

    # Initialize predictor
    supervised_model = ActionPredictionTransformer(
        obs_dim   = obs_dim,
        n_actions = n_actions,
        emb_dim   = config['emb_dim'],
        nhead     = config['nhead'],
        num_layers= config['num_layers'],
        horizon   = config['horizon'],
        dropout   = config['dropout']
    ).to(device)
    supervised_model.load_state_dict(torch.load(supervised_model_path, map_location=device, weights_only=True))
    supervised_model.eval()

    # load the agent
    agent = PPO.load(agent_path)

    eps = {}

    for ep in range(1, num_episodes+1):
        step_counter = 0
        episode_reward = 0
        # Reset env and history buffers
        current_obs, _ = env.reset(seed=seed+ep)
        env.action_space.seed(seed+ep)
        history_obs = [torch.from_numpy(current_obs).float()] * (seq_len)
        history_acts = [torch.tensor(0, dtype=torch.int64)] * (seq_len)

        episode_information = {'actions': {}, 'rewards': {}, 'forecasts': {}, 'acc_results': {}, 'complete_acc_results': 0, 'episode_reward': 0}
        forecast_blueprint = {h: None for h in range(horizon)}
        done = False
        truncated = False
        while not done or truncated:
            action = get_sap_action(supervised_model, agent, current_obs, history_obs, history_acts, horizon, seq_len, device)
            episode_information['actions'][step_counter] = action
            current_obs, reward, done, truncated, info = env.step(action[0])
            history_obs.append(torch.from_numpy(current_obs).float())
            episode_information['rewards'][step_counter] = reward
            episode_reward += reward
            episode_information['forecasts'][step_counter] = forecast_blueprint.copy()
            for h in range(horizon):
                if step_counter - h in episode_information['forecasts'].keys():
                    action_alignment = (action[0] == episode_information['actions'][step_counter - h][h])
                    episode_information['forecasts'][step_counter - h][h] = action_alignment
            episode_information['episode_reward'] += reward
            step_counter += 1
        for h in range(horizon):
            results = []
            for step in episode_information['forecasts'].keys():
                if episode_information['forecasts'][step][h] is not None:
                    results.append(episode_information['forecasts'][step][h])
            episode_information['acc_results'][h] = sum(results) / len(results)
        results = []
        for step in episode_information['forecasts'].keys():
            if any(v is None for v in episode_information['forecasts'][step].values()):
                continue
            if all(episode_information['forecasts'][step].values()):
                results.append(1)
            else:
                results.append(0)
        episode_information['complete_acc_results'] = sum(results) / len(results)
        print(f"Episode {ep} - Reward: {episode_information['episode_reward']} - Forecasting accuracies: {episode_information['acc_results']} - Complete forecasting result: {episode_information['complete_acc_results']}")

        # store the episode information in eps
        eps[ep] = episode_information
            
                
    avg_reward = sum(e['episode_reward'] for e in eps.values()) / len(eps)
    avg_forecasting_accuracies = {k: sum(e['acc_results'][k] for e in eps.values()) / len(eps) for k in range(1, horizon)}
    avg_complete_forecasting_result = sum(e['complete_acc_results'] for e in eps.values()) / len(eps)
    print(f'Testing complete. Average reward: {avg_reward:.2f} - Average forecasting accuracies: {avg_forecasting_accuracies} - Average complete forecasting result: {avg_complete_forecasting_result}')

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--supervised_model", type=str, required=False, help="Path to the supervised model", default=None)
    parser.add_argument("--agent", type=str, required=False, help="Path to the trained agent", default=None)
    parser.add_argument("--env_id", type=str, required=False, help="Environment ID", default="LunarLander-v3")
    parser.add_argument("--num_episodes", type=int, required=False, help="Number of episodes", default=10)
    parser.add_argument("--seed", type=int, required=False, help="Seed", default=42)
    args = parser.parse_args()

    set_global_seed(args.seed)

    sap(args.supervised_model, args.agent, args.env_id, args.num_episodes, args.seed)