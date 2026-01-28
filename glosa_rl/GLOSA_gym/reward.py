import libsumo as traci
import configparser
from typing import Callable, Dict, Any, Optional
from copy import deepcopy
import math

WAITING_THRESHOLD = 0.5 # m/s

class RewardHandler:
    """
    Class to gather rewards from the environment
    """
    def __init__(
        self,
        config: configparser.ConfigParser,
        vehicle_info_manager: Callable,
        individual_benchmark_rewards: Optional[Dict[str, float]] = None
    ):
        # Initialize configuration and reward parameters
        self.config = config
        self.vehicle_info_manager = vehicle_info_manager  # Tracks both learning and non-learning agents
        self.individual_benchmark_rewards = individual_benchmark_rewards
        
        # Load cooperative reward weights from config
        self.ego_weight = config.getfloat("Multi_Agent", "cooperative_ego_reward_factor")
        self.agent_weight = config.getfloat("Multi_Agent", "cooperative_agent_reward_factor")
        self.nonagent_weight = config.getfloat("Multi_Agent", "cooperative_nonagent_reward_factor")
        
        # Initialize active reward components and validate weights
        self.reward_keys = {
            key: self.config.getfloat("Reward", key) 
            for key in self.config._sections["Reward"]
        }
        
        # Validate reward configuration
        if not self.reward_keys:
            raise ValueError("At least one reward option must be active")
            
        # Initialize reward storage
        self.vehicle_rewards = {}

    def update(self, vehicle_cache: Dict[str, Any]):
        """
        Update the reward values for vehicles that should be included in the reward calculation.

        This method processes the vehicle cache to calculate rewards for each vehicle based on the active reward components.

        Args:
            vehicle_cache (Dict[str, Any]): Dictionary containing cached vehicle information including:
                - 'ego': Dict containing ego vehicle info with 'index' key (for centralized setting)
                - Vehicle IDs mapped to dicts with 'speed', 'index' and other vehicle state info

        The method updates self.vehicle_rewards with new reward values for:
            - 'waiting': 1 if vehicle speed < 0.1, 0 otherwise
            - 'step_punishment': 1 for each step
        """
        # Process all vehicles in a single loop
        for vehicle_id, vehicle_info in vehicle_cache.items():
            # Initialize vehicle rewards if not present
            self.vehicle_rewards.setdefault(vehicle_id, {key: [] for key in self.reward_keys})
                
            rewards = self.vehicle_rewards[vehicle_id]
            if 'waiting' in self.reward_keys:
                rewards['waiting'].append(-1 if vehicle_info['speed'] < WAITING_THRESHOLD else 0)
            if 'step_punishment' in self.reward_keys:
                rewards['step_punishment'].append(-1)
            if 'acceleration' in self.reward_keys:
                rewards['acceleration'].append(-abs(vehicle_info['acceleration']))
    
    def return_reward(self) -> float:
        """
        Calculate and return the total reward and reward breakdown.

        This method processes the accumulated rewards for all vehicles and returns both a total
        reward value and a breakdown of rewards by agent type. The rewards are:
        1. Scaled by individual benchmark rewards if provided
        2. Weighted by agent type (ego, agent, non-agent)
        3. Summed to produce the final reward

        Returns:
            tuple: Contains:
                - float: Total combined reward value
                - dict: Reward breakdown with keys:
                    - 'agent': Combined reward for agent vehicles
                    - 'nonagent': Combined reward for non-agent vehicles
        """
        # first get the agent rewards and then the non-agent rewards
        ego_rewards = {key: 0 for key in self.reward_keys}
        agent_rewards = {key: 0 for key in self.reward_keys}
        nonagent_rewards = {key: 0 for key in self.reward_keys}

        for vehicle_id, vehicle_info in self.vehicle_rewards.items():
            if vehicle_id == "ego":
                for key in self.reward_keys:
                    ego_rewards[key] += sum(vehicle_info[key])
            elif vehicle_id in self.vehicle_info_manager.agents:
                for key in self.reward_keys:
                    agent_rewards[key] += sum(vehicle_info[key])
            else:
                for key in self.reward_keys:
                    nonagent_rewards[key] += sum(vehicle_info[key])
        
        # Scale the rewards by the individual benchmark rewards and sum them up (for the agent and non-agent)
        if self.individual_benchmark_rewards is not None:
            scaled_agent_rewards = {key: -(v / (self.individual_benchmark_rewards[key] + 1e-6)) for key, v in agent_rewards.items()}
            scaled_nonagent_rewards = {key: -(v / (self.individual_benchmark_rewards[key] + 1e-6)) for key, v in nonagent_rewards.items()}
            scaled_ego_rewards = {key: -(v / (self.individual_benchmark_rewards[key] + 1e-6)) for key, v in ego_rewards.items()}
            sum_agent_rewards = sum(v for v in scaled_agent_rewards.values()) * self.agent_weight
            sum_nonagent_rewards = sum(v for v in scaled_nonagent_rewards.values()) * self.nonagent_weight
            sum_ego_rewards = sum(v for v in scaled_ego_rewards.values()) * self.ego_weight
        else:
            sum_agent_rewards = sum(v * weight for v, weight in zip(agent_rewards.values(), self.reward_keys.values())) * self.agent_weight
            sum_nonagent_rewards = sum(v * weight for v, weight in zip(nonagent_rewards.values(), self.reward_keys.values())) * self.nonagent_weight
            sum_ego_rewards = sum(v * weight for v, weight in zip(ego_rewards.values(), self.reward_keys.values())) * self.ego_weight
        total_reward = sum_ego_rewards + sum_agent_rewards + sum_nonagent_rewards

        self.vehicle_rewards = {}
        additional_info = {
            'ego': ego_rewards,
            'agent': agent_rewards,
            'nonagent': nonagent_rewards,
        }
        return total_reward, additional_info
