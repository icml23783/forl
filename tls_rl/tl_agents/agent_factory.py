import configparser
import os
from typing import Union

import gymnasium as gym
from stable_baselines3.common.base_class import BaseAlgorithm

from agents.dummy_agents import DummyAgent
from utils.config import algorithm_classes

def agent_factory(agent_type: str, **kwargs) -> Union[DummyAgent, BaseAlgorithm]:
    """Creates and returns an agent based on the specified agent type.
    
    Args:
        agent_type: Type of agent to create ('random', 'rl')
        **kwargs: Additional keyword arguments:
            - rl_model_path: Required for RL agents, path to pretrained model
            
    Returns:
        An instance of the specified agent type
        
    Raises:
        ValueError: If agent_type is not recognized
        FileNotFoundError: If config files cannot be found
        AssertionError: If rl_model_path is missing for RL agents
    """
    if agent_type == 'random':
        return DummyAgent(config=None)
    elif agent_type == 'rl':
        assert 'rl_model_path' in kwargs, "rl_model_path is required for RL agents"
        assert kwargs['rl_model_path'] is not None, "rl_model_path cannot be None"
        rl_model_path = kwargs['rl_model_path']
        
        # Load RL config
        rl_config_path = os.path.join(os.path.dirname(rl_model_path), 'rl_config.ini')
        if not os.path.exists(rl_config_path):
            raise FileNotFoundError(f"RL config file not found: {rl_config_path}")
            
        rl_config = configparser.ConfigParser()
        rl_config.read(rl_config_path)
        
        # Load and return agent
        agent_class = algorithm_classes[rl_config.get('RL-Training', 'rl_agent')]
        return agent_class.load(rl_model_path)
        
    else:
        raise ValueError(f"Unknown agent type: {agent_type}")