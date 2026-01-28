import ast
import configparser
import logging
import os
from typing import Optional, Union

import torch
from gymnasium import spaces
from stable_baselines3.common.policies import ActorCriticPolicy, MultiInputActorCriticPolicy
from SUMO_gym.environment import SumoPhaseTlEnv

from utilss.config import algorithm_classes
from traffic_policies.policy import DtsePolicy, RawTrafficEncoderPolicy, RawTrafficPolicy

def create_agent(
    config: configparser.ConfigParser,
    env: 'SumoPhaseTlEnv',
    experiment_name: str,
    pre_training_path: Optional[str] = None,
    observation_type: str = 'feature',
    base_path: str = None,
    drc: bool = False
) -> Union[ActorCriticPolicy, MultiInputActorCriticPolicy, RawTrafficPolicy, RawTrafficEncoderPolicy, DtsePolicy]:
    """
    Create or load an agent based on `observation_type` and an optional pre-training path.

    :param config: Configuration parser containing settings.
    :param env: The environment in which the agent will operate.
    :param experiment_name: Name of the experiment for logging.
    :param pre_training_path: Optional path to a pre-trained model.
                             Use 'None' or None if no pre-training is required.
    :param observation_type: One of {'raw', 'feature'}:
                            - 'raw': Use RawTrafficPolicy
                            - 'feature': Use Stable Baselines 3 MLP or MultiInputPolicy
    :param base_path: The base path for the agent.
    :return: The initialized (or loaded) agent.
    """

    # Get the RL algorithm class from the config
    agent_class = algorithm_classes[config.get('RL-Training', 'rl_agent')]

    # If a valid pre-training path is provided, load the agent
    if pre_training_path not in (None, 'None'):
        agent = agent_class.load(pre_training_path, env=env, tensorboard_log=None)
        # Overwrite with config values, if desired
        agent.learning_rate = config.getfloat('RL-Training', 'learning_rate')
        agent.num_timesteps = 0
        logging.info(f"Loaded pre-trained agent from {pre_training_path}")
        return agent

    # Otherwise, create a fresh agent
    agent_kwargs = {
        key: ast.literal_eval(value) if isinstance(value, str) else value
        for key, value in config.items(config.get('RL-Training', 'rl_agent'))
    }

    if drc:
        assert observation_type in ['feature'], "Currently only feature observation is supported for DRC"
        policy = DrcPolicy
        policy_kwargs = dict(
            config=config,
            experiment_name=experiment_name,
        )
        logging.info("Creating a DRC agent (DrcPolicy)")

    if observation_type in {'raw'}:
        # Use RawTrafficPolicy
        policy = RawTrafficPolicy
        policy_kwargs = dict(
            config=config,
            experiment_name=experiment_name,
            observation_type=observation_type,
            share_backbone=config.getboolean('Architecture', 'share_backbone'),
            net_arch=[config.getint('Transformer', 'vehicle_embed_dim')],
            base_path=base_path
        )
        logging.info("Creating a RAW agent (RawTrafficPolicy)")

    elif observation_type in {'raw_encoder'}:
        # Use RawTrafficEncoderPolicy
        policy = RawTrafficEncoderPolicy
        embed_dim = config.getint('Transformer', 'vehicle_embed_dim')
        policy_kwargs = dict(
            config=config,
            experiment_name=experiment_name,
            observation_type=observation_type,
            share_backbone=config.getboolean('Architecture', 'share_backbone'),
            base_path=base_path,
            net_arch=[dict(pi=[embed_dim, embed_dim], vf=[embed_dim, embed_dim])]
        )
        logging.info("Creating a RAW_ENCODER agent (RawTrafficEncoderPolicy)")
    elif observation_type in {'feature'}:
        # 'feature': Use MlpPolicy or MultiInputPolicy depending on observation space
        if isinstance(env.observation_space, spaces.Dict):
            policy = 'MultiInputPolicy'
            logging.info("Creating a FEATURE agent with MultiInputPolicy")
        else:
            policy = 'MlpPolicy'
            logging.info("Creating a FEATURE agent with MlpPolicy")

        # Example policy kwargs for the "feature" agent
        policy_kwargs = dict(
            net_arch=list(map(int, config.get('MLP', 'net_arch').split(','))),
            activation_fn=torch.nn.ReLU,
        )
    
    elif observation_type in {'dtse', 'dtse_space'}:
        policy = DtsePolicy
        policy_kwargs = dict(
            config=config,
            experiment_name=experiment_name,
            observation_type=observation_type,
            base_path=base_path
        )
        logging.info("Creating a DTSE agent (DtsePolicy)")
    
    else:
        raise ValueError(f"Invalid observation type: {observation_type}")

    # Instantiate the agent
    agent = agent_class(
        policy=policy,
        env=env,
        verbose=1,
        tensorboard_log=None,
        policy_kwargs=policy_kwargs,
        seed=config.getint('RL-Training', 'seed'),
        learning_rate=config.getfloat('RL-Training', 'learning_rate'),
        **agent_kwargs
    )

    logging.info(f"Created a new agent of type '{observation_type}' with policy '{policy}'")
    return agent

def create_trained_agent(record_config: configparser.ConfigParser, train_config: configparser.ConfigParser, env: SumoPhaseTlEnv, model_path=None):
    algorithm_class = algorithm_classes[train_config.get('RL-Training', 'rl_agent')]
    if model_path is None:
        model_path = os.path.join(record_config.get('Recording', 'model_path'), 'best_model', 'best_model')
    try:
        agent = algorithm_class.load(model_path, env=env)
    except:
        print('agent could not be loaded with env, probably due to different observation or action space')
        agent = algorithm_class.load(model_path)
    
    return agent


