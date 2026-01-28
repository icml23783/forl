"""
Supervised Action Predictor Inference Module

This module provides runtime inference for supervised action forecasting models.
It allows you to run a trained RL agent alongside a supervised forecaster that
predicts the agent's future actions in real-time.

Usage Example 1 - Basic Integration:
------------------------------------
    from forecasting_rl.sap.inference import SAPRunner
    from stable_baselines3 import PPO
    import gymnasium as gym
    
    # Load the supervised forecaster
    sap = SAPRunner("path/to/predictor_best.ckpt", device="cpu")
    
    # Load your trained RL agent
    agent = PPO.load("path/to/agent.zip")
    
    # Create environment
    env = gym.make("YourEnv-v0")
    obs, _ = env.reset()
    sap.reset()  # Reset forecaster history
    
    # Run episode
    while not done:
        # Get action from RL agent
        action, _ = agent.predict(obs, deterministic=True)
        
        # Update forecaster history
        sap.add_transition(obs, action)
        
        # Get future action predictions (if enough history)
        if sap.is_ready():
            future_actions = sap.predict()
            # future_actions is array of shape (horizon,) for discrete or (horizon, action_dim) for continuous
            print(f"Next action: {action}, Future: {future_actions}")
        
        # Execute in environment
        obs, reward, done, truncated, info = env.step(action)

Notes:
------
- The forecaster needs `seq_len` transitions before it can make predictions
- Call `reset()` at the start of each new episode to clear the history
""" 
import argparse
import sys
import os
import torch
import numpy as np
from typing import Union, Optional, Tuple
from collections import deque

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from forecasting_rl.sap.models import load_predictor


class SAPRunner():
    """
    Supervised Action Predictor Runner for inference.
    
    This class manages the history of observations and actions needed for the
    supervised forecaster and provides predictions for future actions.
    """
    
    def __init__(self, sap_path: str, device: str = "cpu"):
        """
        Initialize the SAP Runner.
        
        Args:
            sap_path: Path to the trained predictor checkpoint
            device: Device to run inference on ('cpu' or 'cuda')
        """
        self.sap_path = sap_path
        self.device = device
        
        # Load the model and configuration
        self.load(sap_path)
        
        # Initialize history buffers based on seq_len from config
        self.observation_history = deque(maxlen=self.cfg.seq_len)
        self.action_history = deque(maxlen=self.cfg.seq_len)
        
        # Track if we have enough history for prediction
        self.ready = False
    
    def load(self, sap_path: str):
        """Load the trained predictor model."""
        self.model, self.cfg, _ = load_predictor(sap_path, self.device)
        self.model.eval()  # Set to evaluation mode
        
    def reset(self):
        """Reset the history buffers (e.g., at the start of a new episode)."""
        self.observation_history.clear()
        self.action_history.clear()
        self.ready = False
    
    def add_transition(self, observation: Union[np.ndarray, dict], action: Union[int, np.ndarray]):
        """
        Add a new observation and action to the history.
        
        Args:
            observation: The observation from the environment
            action: The action taken by the RL agent
        """
        # Handle dict observations by flattening
        if isinstance(observation, dict):
            # Flatten dict observation if needed
            obs_array = self._flatten_observation(observation)
        else:
            obs_array = observation
            
        # Handle multi-dimensional observations
        if len(obs_array.shape) > 1:
            obs_array = obs_array.flatten()
            
        self.observation_history.append(obs_array)
        
        # Handle action format
        if isinstance(action, (int, np.integer)):
            action_array = action
        else:
            action_array = action
            
        self.action_history.append(action_array)
        
        # Check if we have enough history
        if len(self.observation_history) >= self.cfg.seq_len:
            self.ready = True
    
    def _flatten_observation(self, obs: dict) -> np.ndarray:
        """Flatten a dictionary observation into a single array."""
        obs_list = []
        for key in sorted(obs.keys()):
            val = obs[key]
            if isinstance(val, (int, float)):
                obs_list.append([val])
            else:
                obs_list.append(np.array(val).flatten())
        return np.concatenate(obs_list)
    
    def predict(self, hidden_features: Optional[np.ndarray] = None) -> Union[np.ndarray, int]:
        """
        Predict future actions based on the current history.
        
        Args:
            hidden_features: Optional hidden features from the RL agent's network
                           (if the model was trained with use_hidden_features=True)
        
        Returns:
            Predicted actions for the next 'horizon' timesteps.
            For discrete actions: shape (horizon,)
            For continuous actions: shape (horizon, action_dim)
        """
        if not self.ready:
            raise RuntimeError(
                f"Not enough history for prediction. Need {self.cfg.seq_len} transitions, "
                f"have {len(self.observation_history)}"
            )
        
        # Convert history to tensors
        s_seq = torch.from_numpy(np.array(list(self.observation_history))).float()
        
        if self.cfg.continuous_actions:
            a_seq = torch.from_numpy(np.array(list(self.action_history))).float()
        else:
            a_seq = torch.from_numpy(np.array(list(self.action_history))).long()
        
        # Handle hidden features
        if self.cfg.use_hidden_features:
            if hidden_features is None:
                raise ValueError("Model expects hidden features but none were provided")
            h = torch.from_numpy(hidden_features).float()
        else:
            # Provide dummy hidden features if not used
            h = torch.zeros(1).float()
        
        # Add batch dimension
        s_seq = s_seq.unsqueeze(0).to(self.device)
        a_seq = a_seq.unsqueeze(0).to(self.device)
        h = h.unsqueeze(0).to(self.device)
        
        # Make prediction
        with torch.no_grad():
            if self.cfg.continuous_actions:
                predictions = self.model(s_seq, a_seq, h)
                # Remove batch dimension
                predictions = predictions.squeeze(0).cpu().numpy()
            else:
                logits, predictions = self.model(s_seq, a_seq, h)
                # Remove batch dimension
                predictions = predictions.squeeze(0).cpu().numpy()
        
        return predictions
    
    def get_config(self) -> dict:
        """Get the model configuration."""
        return self.cfg
    
    def is_ready(self) -> bool:
        """Check if the runner has enough history to make predictions."""
        return self.ready
    
    @staticmethod
    def extract_hidden_features(agent, observation, layer_depth: int = -2) -> np.ndarray:
        """
        Extract hidden features from the RL agent's policy network.
        
        This is useful when the supervised predictor was trained with hidden features.
        The hidden features are extracted from intermediate layers of the agent's
        policy network.
        
        Args:
            agent: The trained RL agent (PPO, DQN, or A2C)
            observation: The current observation
            layer_depth: Which layer to extract features from. 
                        -1 = last layer, -2 = second-to-last layer, etc.
        
        Returns:
            Hidden features as a numpy array
        """
        try:
            # Import here to avoid circular dependency
            sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            from wmu.feature_hooks import capture_actor_inputs
            
            # Capture hidden features using the same method as during training
            with capture_actor_inputs(agent, to_numpy=True) as (feats, meta):
                if not isinstance(observation, dict):
                    if hasattr(agent, 'observation_space') and observation.shape != agent.observation_space.shape:
                        observation = observation.reshape(agent.observation_space.shape)
                _ = agent.predict(observation, deterministic=True)
            
            # Extract the requested layer
            # The features are numbered 1..N in the feats dict
            N = len(feats)
            layer_map = {-(i): N - i + 1 for i in range(1, N + 1)}
            
            if layer_depth not in layer_map:
                raise ValueError(f"Layer depth {layer_depth} not valid. Available: {list(layer_map.keys())}")
            
            layer_idx = layer_map[layer_depth]
            return feats[layer_idx]
            
        except ImportError:
            raise ImportError(
                "Cannot extract hidden features. Make sure feature_hooks module is available."
            )


if __name__ == "__main__":
    from forecasting_rl.forl.utils import make_prediction_env
    from stable_baselines3.common.vec_env import DummyVecEnv
    from stable_baselines3.common.vec_env.vec_monitor import VecMonitor
    parser = argparse.ArgumentParser(description="Run inference with supervised action predictor")
    parser.add_argument(
        "--sap_path", 
        type=str, 
        required=False, 
        help="Path to the supervised action predictor checkpoint", 
        default="forl/training/tls/PPO_h1_addpr_gamma0.99_glosaFalse_seed42/sap/horizon4_seq1_usesimFalse_MLP/predictor_best.ckpt"
    )
    parser.add_argument(
        "--rl_agent_path",
        type=str,
        required=False,
        help="Path to the trained RL agent",
        default="forl/training/tls/PPO_h1_addpr_gamma0.99_glosaFalse_seed42/final.zip"
    )
    parser.add_argument(
        "--env_id",
        type=str,
        required=False,
        help="Environment ID for testing (optional)",
        default="tls"
    )
    parser.add_argument(
        "--num_episodes",
        type=int,
        default=1,
        help="Number of episodes to run for demonstration"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda"],
        help="Device to run inference on"
    )
    args = parser.parse_args()

    # Initialize the SAP Runner
    print(f"Loading supervised action predictor from: {args.sap_path}")
    sap_runner = SAPRunner(args.sap_path, device=args.device)
    
    print(sap_runner.model)
    
    # If RL agent path and environment are provided, run a demonstratio
    from stable_baselines3 import PPO
    import gymnasium as gym
    
    # Load RL agent
    print(f"Loading RL agent from: {args.rl_agent_path}")

    # If needed, set up TLS generator -- here we assume not needed, or patch if used for TLS
    tls_env_generator = None

    # Use DummyVecEnv as in train.py (single env, sequential)
    def make_env():
        return make_prediction_env(
            args.env_id,
            forecast_horizon=1,
            direct_penalty=False,
            forecasting_penalty=0.0,
            forecasting_penalty_decay=0.0,
            add_predictions_to_state=False,
            forecasting_penalty_delay=0,
            tls_env_generator=tls_env_generator,
            test=True,
        )
    env = DummyVecEnv([make_env])
    env = VecMonitor(env)

    # Load RL agent like train.py, using the environment for device/autoshape
    agent = PPO.load(args.rl_agent_path, env=env, device=args.device)

    
    for episode in range(args.num_episodes):
        print(f"\n--- Episode {episode + 1}/{args.num_episodes} ---")
        obs = env.reset()
        sap_runner.reset()
        
        step = 0
        done = False
        truncated = False
        total_reward = 0
        
        while not (done or truncated):
            # RL agent predicts next action
            action, _ = agent.predict(obs, deterministic=True)
            
            # Add current observation and action to history
            sap_runner.add_transition(obs, action)
            
            # If we have enough history, predict future actions
            if sap_runner.is_ready():
                try:
                    # Extract hidden features if the model uses them
                    if sap_runner.cfg.use_hidden_features:
                        hidden_features = SAPRunner.extract_hidden_features(
                            agent, 
                            obs, 
                            layer_depth=sap_runner.cfg.hidden_features_depth
                        )
                        future_actions = sap_runner.predict(hidden_features=hidden_features)
                    else:
                        future_actions = sap_runner.predict()
                    
                    print(f"Step {step}: RL Action = {action}, Forecasted Actions = {future_actions}")
                except Exception as e:
                    print(f"Step {step}: RL Action = {action}, Forecast failed: {e}")
            else:
                print(f"Step {step}: RL Action = {action}, Building history... ({len(sap_runner.observation_history)}/{sap_runner.cfg.seq_len})")
            
            # Execute action in environment
            obs, reward, done, info = env.step(action)
            total_reward += reward
            step += 1
        
   
    env.close()
