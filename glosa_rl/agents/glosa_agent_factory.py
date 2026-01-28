

from glosa_rl.agents.classic_agent import ClassicAgent
from glosa_rl.agents.dummy_agents import NormalAgent, DummyAgent
from typing import Union, Callable, Optional
import configparser
import os
from glosa_rl.glosa_utils.config import algorithm_classes
from stable_baselines3.common.base_class import BaseAlgorithm
from glosa_rl.agents.wrappers import CentralMaWrapper, DecentralizedWrapper


class AgentFactory:
    """Factory class for creating different types of agents."""
    
    def __init__(self, agent_type: Optional[str]=None, **kwargs):
        """Initialize the agent factory.
        
        Args:
            agent_type: Type of agent to create ('classic', 'normal', 'dummy', or 'rl')
            env: Environment instance
            **kwargs: Additional keyword arguments:
                - rl_model_path: Required for RL agents, path to pretrained model
        """
        if agent_type is None:
            raise ValueError("agent_type is required")
        self.agent_type = agent_type
        self.kwargs = kwargs
    
    def init_env(self, env: Callable):
        """Pass the environment to the agent factory."""
        self.env = env
        
    def create(self) -> Union[ClassicAgent, NormalAgent, DummyAgent, BaseAlgorithm]:
        """Creates and returns an agent based on the specified agent type.
        
        Returns:
            An instance of the specified agent type
            
        Raises:
            ValueError: If agent_type is not recognized
            FileNotFoundError: If config files cannot be found
            AssertionError: If rl_model_path is missing for RL agents
        """
        if self.agent_type == 'classic':
            return self._create_classic_agent()
        elif self.agent_type in ['normal', 'dummy']:
            return self._create_dummy_agent()
        elif self.agent_type == 'rl':
            return self._create_rl_agent()
        else:
            raise ValueError(f"Unknown agent type: {self.agent_type}")
            
    def _create_classic_agent(self) -> Union[ClassicAgent, CentralMaWrapper]:
        """Creates a classic GLOSA agent."""
        glosa_config = configparser.ConfigParser()
        classic_config = configparser.ConfigParser()
        
        config_files = {
            'glosa': '~/Multi-GLOSA/GLOSA_RL_plus/configs/glosa_config.ini',
            'classic': '~/Multi-GLOSA/GLOSA_RL_plus/configs/classic_config.ini'
        }

        config_files = {k: os.path.expanduser(v) for k, v in config_files.items()}
        
        for config, path in config_files.items():
            if not os.path.exists(path):
                raise FileNotFoundError(f"Config file not found: {path}")
                
        glosa_config.read(config_files['glosa'])
        classic_config.read(config_files['classic'])
        glosa_config._sections.update(classic_config._sections)

        agent = ClassicAgent(glosa_config)

        if glosa_config.getboolean('Simulation', 'centralized'):
            # wrap single agent to function in the centralized multi-agent environment (will return a list of actions)
            return CentralMaWrapper(agent)
        
        return agent
        
    def _create_dummy_agent(self) -> Union[NormalAgent, DummyAgent]:
        """Creates a dummy or normal agent."""
        agent_class = NormalAgent if self.agent_type == 'normal' else DummyAgent
        return agent_class(config=None)
        
    def _create_rl_agent(self) -> BaseAlgorithm:
        """Creates a reinforcement learning agent."""
        assert 'rl_model_path' in self.kwargs, "rl_model_path is required for RL agents"
        assert self.kwargs['rl_model_path'] is not None, "rl_model_path cannot be None"
        rl_model_path = self.kwargs['rl_model_path']
        
        rl_config_path = os.path.join(os.path.dirname(rl_model_path), 'rl_config.ini')
        if not os.path.exists(rl_config_path):
            raise FileNotFoundError(f"RL config file not found: {rl_config_path}")
            
        rl_config = configparser.ConfigParser()
        rl_config.read(rl_config_path)
        
        agent_class = algorithm_classes[rl_config.get('RL-Training', 'rl_agent')]
        return agent_class.load(rl_model_path)