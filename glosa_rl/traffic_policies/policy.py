import configparser
from typing import Union, Optional, Tuple
from stable_baselines3.common.distributions import (
    BernoulliDistribution,
    CategoricalDistribution,
    DiagGaussianDistribution,
    Distribution,
    MultiCategoricalDistribution,
)

import numpy as np
import torch
import torch as th
from typing import Dict, List
import os
from einops import rearrange
from torch import Tensor
import ast

from gymnasium import spaces
from stable_baselines3.common.policies import MultiInputActorCriticPolicy
from stable_baselines3.common.type_aliases import Schedule
import torch.nn as nn

from glosa_utils.config import algorithm_classes
torch.set_default_dtype(torch.float32)
from traffic_policies.traffic_to_action_transformerencoder import TrafficToActionTransformerEncoder

class BaseTrafficPolicy(MultiInputActorCriticPolicy):
    """
    A base class that encapsulates the shared behavior/logic between
    different traffic policies, such as RawTrafficPolicy and DtsePolicy.
    Each derived class only has to implement the environment-specific
    logic and the actual policy/value networks.

    To use this:
      - Subclass it (e.g., RawTrafficPolicy, DtsePolicy).
      - Override the _ENV_TYPE class attribute (e.g., 'raw', 'dtse').
      - Override the _extract_env_info and _build_networks methods to
        customize environment info extraction and model creation.
    """

    _ENV_TYPE: str = None  # E.g., 'raw' or 'dtse' in child classes

    def __init__(
        self,
        observation_space: spaces.Dict,
        action_space: Union[spaces.Discrete, spaces.MultiDiscrete],
        lr_schedule: Schedule,
        *args,
        **kwargs
    ):
        # Read config and experiment name, then remove them from kwargs
        self.config = kwargs.get("config", configparser.ConfigParser())
        self.base_path = kwargs.get("base_path", None)
        self.experiment_name = kwargs.get("experiment_name", None)
        self.observation_type = kwargs.get("observation_type", None)
        if self.base_path is None:
            self.base_path = self.observation_type
        if "observation_type" in kwargs:
            del kwargs["observation_type"]
        if "base_path" in kwargs:
            del kwargs["base_path"]
        if "config" in kwargs:
            del kwargs["config"]
        if "experiment_name" in kwargs:
            del kwargs["experiment_name"]
        if "share_backbone" in kwargs:
            self.share_backbone = kwargs["share_backbone"]
            del kwargs["share_backbone"]

        # Load environment info
        env_information = self._load_env_information(self.base_path)

        # Extract environment-related attributes from env_information
        self._extract_env_info(env_information)

        # Call super init from stable-baselines
        super().__init__(observation_space, action_space, lr_schedule, *args, **kwargs)

        # adapt the action net get bs, num_vehicles, num_features and return a single value which is then concatenated
        self.action_net = VehicleActionNet()

        # Build the policy and value networks
        policy_net, value_net = self._build_networks()

        # Create the mlp_extractor from the policy and value networks
        self.mlp_extractor = CustomMLPExtractor(policy_net, value_net)

        # Reference to policy and value networks is not needed anymore
        del policy_net
        del value_net

        # Reinitialize the optimizer with our newly constructed modules
        self._setup_optimizer(lr_schedule)

        # Initialize weights randomly or with pre-trained weights
        pi_weights_path = self.config.get("RL_Network", "pi_weights_path", fallback=None)
        vf_weights_path = self.config.get("RL_Network", "vf_weights_path", fallback=None)

        pi_weights = pi_weights_path if pi_weights_path != "None" else None
        vf_weights = vf_weights_path if vf_weights_path != "None" else None

        self._initialize_weights(
            pi_weights=pi_weights,
            vf_weights=vf_weights,
        )

    def _load_env_information(self, base_path: str) -> Dict:
        """
        Load environment information from a numpy file based on the observation type.

        Args:
            observation_type (str): Type of observation space to load information for.
                                  Common values are 'raw' for RawTrafficPolicy or
                                  'dtse' for DtsePolicy.

        Returns:
            Dict: Dictionary containing environment information including:
                - states_dict: Dictionary mapping state names to their dimensions
                - multiplier_dict: Dictionary of scaling factors for each state
                - Additional environment-specific configuration
        Raises:
            FileNotFoundError: If the environment information file does not exist
            ValueError: If the observation_type is not supported
        """
        path = os.path.join(base_path, self.experiment_name, "env_information.npy")
        env_information = np.load(path, allow_pickle=True).item()
        return env_information

    def _extract_env_info(self, env_information: Dict):
        """
        Extract environment-specific info from the loaded env_information.
        Child classes can override this to store additional attributes
        or handle different dictionary structures.
        """
        # Example base structure—child classes override or extend this.
        self.observation_dict = env_information["states_dict"]
        self.state_multiplier_dict = env_information["multiplier_dict"]
        # Example placeholders (child classes will set properly)
        self.num_actions = None
        self.num_feature_features = None

    def _build_networks(self):
        """
        Construct the policy (actor) and value (critic) networks.
        Each subclass must implement how it builds its specific networks.
        Must return: (policy_net, value_net)
        """
        raise NotImplementedError("Child classes must implement _build_networks.")

    def _setup_optimizer(self, lr_schedule):
        # Set up the optimizer with the parameters of all components
        self.optimizer = self.optimizer_class(
            self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs
        )

    def _initialize_weights(self, pi_weights: Optional[str] = None, vf_weights: Optional[str] = None):
        if pi_weights is not None:
            update_pretrained_weights(
                pretrained_path=pi_weights,
                modules=["mlp_extractor.policy_net", "action_net"],
                config=self.config,
                current_policy=self
            )
        if vf_weights is not None:
            update_pretrained_weights(
                pretrained_path=vf_weights,
                modules=["mlp_extractor.value_net", "value_net"],
                config=self.config,
                current_policy=self
            )

    def preprocess_observation(self, observation: Dict[str, Union[np.ndarray, Tensor]], device: torch.device) -> Dict[str, Tensor]:
        """Preprocesses the observation dictionary before passing it through the networks.

        This method handles any necessary preprocessing of raw observations, such as
        converting numpy arrays to tensors, reshaping tensors, and moving them to 
        the correct device. It also removes any metadata keys like 'id' that aren't 
        needed for the policy.

        Args:
            observation (Dict[str, Union[np.ndarray, Tensor]]): Dictionary of observations,
                where each value can be either a numpy array or PyTorch tensor
            device (torch.device): Device to move the tensors to (CPU/GPU)

        Returns:
            Dict[str, Tensor]: Preprocessed observation dictionary with all values as
                properly shaped PyTorch tensors on the specified device
        """
        # remove the id key if it exists
        if 'id' in observation:
            del observation['id']
        # Convert all observations to torch tensors, move them to the right device
        tensor_dict = {}
        for key, value in observation.items():
            if not isinstance(value, torch.Tensor):
                value = torch.as_tensor(value, dtype=torch.float32)
            if value.ndim == 1:
                # E.g., shape (feature_dim,) => (1, feature_dim)
                value = value.unsqueeze(0)
            tensor_dict[key] = value.to(device)
        return tensor_dict

    def forward(self, obs: Dict[str, Union[np.ndarray, Tensor]], deterministic: bool = False):
        # Preprocess observation
        obs = self.preprocess_observation(obs, device=self.device)

        # Obs goes to both actor and critic
        pi_features = obs
        vf_features = obs

        # Pass features through policy and value networks
        latent_pi = self.mlp_extractor.forward_actor(pi_features)
        latent_vf = self.mlp_extractor.forward_critic(vf_features)

        # Compute action logits and values
        logits = self.action_net(latent_pi)
        values = self.value_net(latent_vf)

        # Create the action distribution
        distribution = self._get_action_dist_from_logits(logits)

        # Sample actions
        actions = distribution.get_actions(deterministic=deterministic)
        log_prob = distribution.log_prob(actions)

        return actions, values, log_prob

    def _get_action_dist_from_logits(self, logits: Tensor) -> Distribution:
        # Reuse stable-baselines distributions logic
        if isinstance(self.action_dist, DiagGaussianDistribution):
            return self.action_dist.proba_distribution(logits, self.log_std)
        elif isinstance(self.action_dist, CategoricalDistribution):
            return self.action_dist.proba_distribution(action_logits=logits)
        elif isinstance(self.action_dist, MultiCategoricalDistribution):
            return self.action_dist.proba_distribution(action_logits=logits)
        elif isinstance(self.action_dist, BernoulliDistribution):
            return self.action_dist.proba_distribution(action_logits=logits)
        else:
            raise ValueError("Invalid action distribution")

    def predict(
        self,
        observation: Dict[str, Union[np.ndarray, Tensor]],
        state: Optional[Tuple[np.ndarray, ...]] = None,
        mask: Optional[np.ndarray] = None,
        deterministic: bool = False
    ) -> Tuple[np.ndarray, Optional[Tuple[np.ndarray, ...]]]:
        # Preprocess observation
        obs_tensor = self.preprocess_observation(observation, device=self.device)

        # Forward pass
        with torch.no_grad():
            actions, _, _ = self.forward(obs_tensor, deterministic=deterministic)

        # Convert actions to numpy
        actions = actions.cpu().numpy()
        return actions, state

    def evaluate_actions(self, obs: Dict[str, Tensor], actions: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        # Preprocess observation
        obs = self.preprocess_observation(obs, device=self.device)

        # Extract features
        pi_features = obs
        vf_features = obs

        # Pass features through policy and value networks
        latent_pi = self.mlp_extractor.forward_actor(pi_features)
        latent_vf = self.mlp_extractor.forward_critic(vf_features)

        # Compute action logits and values
        logits = self.action_net(latent_pi)
        values = self.value_net(latent_vf)

        # Create the action distribution
        distribution = self._get_action_dist_from_logits(logits)

        # Compute log probability and entropy
        log_prob = distribution.log_prob(actions)
        entropy = distribution.entropy()

        return values, log_prob, entropy

    def predict_values(self, obs: Dict[str, Union[np.ndarray, Tensor]]) -> Tensor:
        # Preprocess observation
        obs = self.preprocess_observation(obs, device=self.device)

        # Extract features
        vf_features = obs

        # Pass features through value network
        latent_vf = self.mlp_extractor.forward_critic(vf_features)
        values = self.value_net(latent_vf)
        return values


class RawTrafficEncoderPolicy(BaseTrafficPolicy):

    _ENV_TYPE = "raw"

    def _extract_env_info(self, env_information: Dict):
        super()._extract_env_info(env_information)
        # Additional or overridden environment info for 'raw'
        self.max_vehicles = env_information["multiplier_dict"].get("raw_traffic", [0])[0]
        self.observation_information = env_information["multiplier_dict"]

    def _build_networks(self):
        # Build the traffic transformer networks
        transformer_params = {
            "observation_information": self.observation_information,
            "tokenizer_information": ast.literal_eval(self.config.get("RL-Observation", "tokenizer_information")),
            "encoder_features": ast.literal_eval(self.config.get("RL-Observation", "encoder_features")),
            "embed_dim": self.config.getint("Transformer", "vehicle_embed_dim"),
            "num_encoder_layers": self.config.getint("Transformer", "num_encoder_layers"),
            "num_encoder_heads": self.config.getint("Transformer", "num_encoder_heads"),
            "encoder_dropout": self.config.getfloat("Transformer", "encoder_dropout"),
            "apply_masking": self.config.getboolean("RL-Observation", "vehicle_masking"),
            "add_type_embedding": self.config.getboolean("RL-Observation", "type_embedding"),
            "encoder_policy_output": 'glosa_vehicles' if self.config.getboolean("Simulation", 'centralized') else 'ego',
            "encoder_value_output": 'cls', 
        }

        policy_head = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64,64), nn.ReLU()) 
        value_head = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64,64), nn.ReLU())

        if self.share_backbone:
            shared = TrafficToActionTransformerEncoder(**transformer_params)
            policy_net = BackboneWithHead(shared, policy_head)
            value_net = BackboneWithHead(shared, value_head)
        else:
            policy_backbone = TrafficToActionTransformerEncoder(**transformer_params)
            policy_net = BackboneWithHead(policy_backbone, policy_head)    
            value_backbone = TrafficToActionTransformerEncoder(**transformer_params)
            value_net = BackboneWithHead(value_backbone, value_head)
        return policy_net, value_net

    def pad_raw_traffic(self, raw_traffic: Tensor) -> Tensor:
        if len(raw_traffic.shape) == 2:
            raw_traffic = raw_traffic.unsqueeze(0)
        batch_size = raw_traffic.shape[0]
        num_vehicles = raw_traffic.shape[1]
        feature_dim = raw_traffic.shape[2]
        if num_vehicles < self.max_vehicles:
            padding_size = self.max_vehicles - num_vehicles
            padding = torch.zeros(
            batch_size, padding_size, feature_dim, device=raw_traffic.device
            )
            raw_traffic = torch.cat([raw_traffic, padding], dim=1)
        return raw_traffic

    def preprocess_observation(self, observation: Dict[str, Union[np.ndarray, Tensor]], device: torch.device) -> Dict[str, Tensor]:
        tensor_dict = super().preprocess_observation(observation, device)
        # Additional step: pad raw_traffic if present
        if "raw_traffic" in tensor_dict:
            tensor_dict["raw_traffic"] = self.pad_raw_traffic(tensor_dict["raw_traffic"])
        return tensor_dict

class RawTrafficPolicy(BaseTrafficPolicy):

    _ENV_TYPE = "raw_encoder"

    def _extract_env_info(self, env_information: Dict):
        super()._extract_env_info(env_information)
        # Additional or overridden environment info for 'raw'
        self.max_vehicles = env_information["multiplier_dict"].get("raw_traffic", [0])[0]
        self.observation_information = env_information["multiplier_dict"]

    def _build_networks(self):
        # Build the traffic transformer networks
        transformer_params = {
            "observation_information": self.observation_information,
            "tokenizer_information": ast.literal_eval(self.config.get("RL-Observation", "tokenizer_information")),
            "encoder_features": ast.literal_eval(self.config.get("RL-Observation", "encoder_features")),
            "embed_dim": self.config.getint("Transformer", "vehicle_embed_dim"),
            "num_encoder_layers": self.config.getint("Transformer", "num_encoder_layers"),
            "num_encoder_heads": self.config.getint("Transformer", "num_encoder_heads"),
            "encoder_dropout": self.config.getfloat("Transformer", "encoder_dropout"),
            "encoder_output": self.config.get("Transformer", "encoder_output"),
            "type_embedding": self.config.getboolean("RL-Observation", "type_embedding"),
            "num_actions": self.num_actions,
            "decoder_embed_dim": self.config.getint("Transformer", "decoder_embed_dim"),
            "num_decoder_layers": self.config.getint("Transformer", "num_decoder_layers"),
            "num_decoder_heads": self.config.getint("Transformer", "num_decoder_heads"),
            "decoder_dim_feedforward": self.config.getint("Transformer", "decoder_dim_feedforward"),
            "decoder_head_dim": self.config.getint("Transformer", "decoder_head_dim"),
            "decoder_dropout": self.config.getfloat("Transformer", "decoder_dropout"),
            "apply_masking": self.config.getboolean("RL-Observation", "vehicle_masking"),
        }

        policy_net = TrafficToActionTransformer(**transformer_params)
        value_net = TrafficToActionTransformer(**transformer_params)
        return policy_net, value_net

    def pad_raw_traffic(self, raw_traffic: Tensor) -> Tensor:
        batch_size = raw_traffic.shape[0]
        num_vehicles = raw_traffic.shape[1]
        feature_dim = raw_traffic.shape[2]
        if num_vehicles < self.max_vehicles:
            padding_size = self.max_vehicles - num_vehicles
            padding = torch.zeros(
                batch_size, padding_size, feature_dim, device=raw_traffic.device
            )
            raw_traffic = torch.cat([raw_traffic, padding], dim=1)
        return raw_traffic

    def preprocess_observation(self, observation: Dict[str, Union[np.ndarray, Tensor]], device: torch.device) -> Dict[str, Tensor]:
        tensor_dict = super().preprocess_observation(observation, device)
        # Additional step: pad raw_traffic if present
        if "raw_traffic" in tensor_dict:
            tensor_dict["raw_traffic"] = self.pad_raw_traffic(tensor_dict["raw_traffic"])
        return tensor_dict


class DtsePolicy(BaseTrafficPolicy):

    _ENV_TYPE = "dtse"

    def _extract_env_info(self, env_information: Dict):
        super()._extract_env_info(env_information)
        # Additional or overridden environment info for 'dtse'
        self.dtse_size = env_information["multiplier_dict"][self.observation_type]
        self.num_feature_features = env_information["multiplier_dict"]["volume_tl_index"][0] if "volume_tl_index" in env_information["multiplier_dict"] else 0
        self.num_actions = env_information["multiplier_dict"]["current_action"][0]
        self.num_v2x_features = env_information["multiplier_dict"]["v2x_penetration"][0] if "v2x_penetration" in env_information["multiplier_dict"] else 0

    def _build_networks(self):
        # Build the CNN networks for dtse
        cnn_params = {
            "dtse_shape": self.dtse_size,
            "num_features": self.num_feature_features + self.num_actions + self.num_v2x_features,
            "observation_type": self.observation_type,
        }
        policy_net = DtseToActionCnn(**cnn_params)
        value_net = DtseToActionCnn(**cnn_params)
        return policy_net, value_net


class CustomMLPExtractor(nn.Module):
    def __init__(self, policy_net: nn.Module, value_net: nn.Module):
        super(CustomMLPExtractor, self).__init__()
        self.policy_net = policy_net
        self.value_net = value_net

    def forward(self, features):
        # Not used directly, but required for compatibility
        raise NotImplementedError("Use forward_actor and forward_critic instead.")

    def forward_actor(self, features):
        return self.policy_net(features, output_value=False)

    def forward_critic(self, features):
        return self.value_net(features, output_value=True)


def update_pretrained_weights(pretrained_path: str, modules: List[str], config: configparser.ConfigParser, current_policy: nn.Module):
    if pretrained_path.endswith('.zip'): # Load weights from saved stable baselines model
        algorithm_class = algorithm_classes[config.get('RL-Training', 'rl_agent')]
        loaded_policy_params = algorithm_class.load(pretrained_path).policy.state_dict()
        for module in modules:
            params = {k: v for k, v in loaded_policy_params.items() if k.startswith(module)}
            current_policy.load_state_dict(params, strict=False)
    elif pretrained_path.endswith('.pth'): # Load weights from pre-training
        loaded_params = th.load(pretrained_path)
        for module in modules:
            mlp_params = {}
            if module in ['mlp_extractor.policy_net', 'mlp_extractor.value_net']:
                for t in loaded_params['model']:
                    mlp_params[f'{module}.{t}'] = loaded_params['model'][t]
            elif module in ['action_net', 'value_net']:
                for t in loaded_params['prediction_head']:
                    mlp_params[f'{module}.{t[t.find(".")+1:]}'] = loaded_params['prediction_head'][t]
            else:
                raise ValueError(f"Unknown module: {module}")
            current_policy.load_state_dict(mlp_params, strict=False)
    else:
        raise NotImplementedError("Loading weights from a file is not implemented yet")

def preprocess_features(observation, observation_dict, multiplier_dict, network_type, use_sequence, sequence_dict):
    if not use_sequence:
        observation = {key: value for key, value in observation.items() if key == '0'}
    if network_type in SEQUENCE_NETWORKS:
        total_len_features = {key: len(observation_dict[key]) * multiplier_dict[key] for key in observation_dict.keys()}
        
        for i, obs in observation.items():
            splitted_obs = {}
            start = 0
            for key, total_len in total_len_features.items():
                # Slice the observation
                end = start + total_len
                chunk = obs[:, start:end]
                
                # Rearrange if sequence processing is required
                if sequence_dict.get(key, False):
                    chunk = rearrange(chunk, 'b (s n) -> b s n', s=len(observation_dict[key]), n=multiplier_dict[key])
                
                splitted_obs[key] = chunk
                start = end
            
            observation[i] = splitted_obs
    else:
        obs = []
        for s in observation:
            obs.append(observation[s])
        obs = torch.cat(obs, dim=1)
        observation = obs
    return observation


class BackboneWithHead(nn.Module):
    def __init__(self, shared_backbone, head):
        super(BackboneWithHead, self).__init__()
        self.shared_backbone = shared_backbone
        self.head = head

    def forward(self, x, **kwargs):
        x = self.shared_backbone(x, **kwargs)
        #x = self.head(x)
        return x

class VehicleActionNet(nn.Module):
    def __init__(self, num_features=64):
        super(VehicleActionNet, self).__init__()
        self.num_features = num_features
        self.action_net = nn.Sequential(
            nn.Linear(self.num_features, 1),
        )

    def forward(self, x):
        multi_action = self.action_net(x) # shape: (bs, num_vehicles, 1)
        multi_action = multi_action.reshape(multi_action.shape[0], -1) # shape: (bs, num_vehicles)
        return multi_action
        
          