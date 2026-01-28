import configparser
import os
import logging
from typing import Union
from GLOSA_gym.environment import DecentralizedGlosaEnv, CentralizedGlosaEnv
from traffic_policies.policy import RawTrafficPolicy, DtsePolicy, RawTrafficEncoderPolicy
from traffic_policies.multi_policy import MultiRawTrafficEncoderPolicy
from stable_baselines3.common.policies import ActorCriticPolicy, MultiInputActorCriticPolicy
from glosa_utils.config import get_algorithm_class
from gymnasium import spaces
import torch
import ast
from typing import Optional

def create_agent(
    config: configparser.ConfigParser,
    env: DecentralizedGlosaEnv | CentralizedGlosaEnv, 
    experiment_name: str,
    pre_training_path: Optional[str] = None,
    pre_training_reset: bool = True,
    observation_type: str = 'feature',
    central_im: bool = False,
    ) -> Union[ActorCriticPolicy, MultiInputActorCriticPolicy, RawTrafficPolicy, RawTrafficEncoderPolicy, DtsePolicy]:
    """
    Create or load an agent based on `observation_type` and an optional pre-training path.

    :param config: Configuration parser containing settings.
    :param env: The environment in which the agent will operate.
    :param experiment_name: Name of the experiment for logging.
    :param pre_training_path: Optional path to a pre-trained model.
                             Use 'None' or None if no pre-training is required.
    :param pre_training_reset: Whether to reset the pre-trained agetn learning parameters
    :param observation_type: One of {'raw', 'feature'}:
                            - 'raw': Use RawTrafficPolicy
                            - 'feature': Use Stable Baselines 3 MLP or MultiInputPolicy
    :return: The initialized (or loaded) agent.
    """

    # Get the RL algorithm class from the config
    agent_class = get_algorithm_class(
        config.get('RL-Agent', 'rl_agent'),
        dict_action_space=isinstance(env.action_space, spaces.Dict)
    )
    # If a valid pre-training path is provided, load the agent
    if pre_training_path is not None:
        agent = agent_class.load(pre_training_path, env=env)
        if pre_training_reset:
            agent.learning_rate = config.getfloat('RL-Training', 'learning_rate')
            agent.num_timesteps = 0
        logging.info(f"Loaded pre-trained agent from {pre_training_path}")
        return agent

    # Otherwise, create a fresh agent
    agent_kwargs = { # TODO: add agent-specific kwargs
    }
    try:
        sumo_path = env.env_method('get_sumo_path')[0]
    except:
        sumo_path = env.get_sumo_path()
    if central_im:
        policy = MultiRawTrafficEncoderPolicy
        policy_kwargs = dict(
            config=config,
            base_path=os.path.dirname(os.path.dirname(sumo_path)),
            experiment_name=experiment_name,
            observation_type=observation_type,
            share_backbone=config.getboolean('Architecture', 'share_backbone'),
            net_arch=[config.getint('Transformer', 'vehicle_embed_dim')]
        )
    else:
        if observation_type in {'raw'}:
            policy = RawTrafficPolicy
            policy_kwargs = dict(
                config=config,
                base_path=os.path.dirname(os.path.dirname(sumo_path)),
                experiment_name=experiment_name,
                observation_type=observation_type,
                share_backbone=config.getboolean('Architecture', 'share_backbone'),
                net_arch=[config.getint('Transformer', 'vehicle_embed_dim')]   
            )
            logging.info("Creating a RAW agent (RawTrafficPolicy)")
        elif observation_type in {'raw_encoder'}:
            policy = RawTrafficEncoderPolicy
            policy_kwargs = dict(
                config=config,
                base_path=os.path.dirname(os.path.dirname(sumo_path)),
                experiment_name=experiment_name,
                observation_type=observation_type,
                share_backbone=config.getboolean('Architecture', 'share_backbone'),
                net_arch=[config.getint('Transformer', 'vehicle_embed_dim')]
            )
            logging.info("Creating a RAW_ENCODER agent (RawTrafficEncoderPolicy)")
        elif observation_type in {'feature'}:
            if isinstance(env.observation_space, spaces.Dict):
                policy = 'MultiInputPolicy'
                logging.info("Creating a FEATURE agent with MultiInputPolicy")
            else:
                policy = 'MlpPolicy'
                logging.info("Creating a FEATURE agent with MlpPolicy")

            policy_kwargs = dict(
                net_arch=list(map(int, config.get('MLP', 'net_arch').split(','))),
                activation_fn=torch.nn.ReLU,
            )
        
        elif observation_type in {'dtse', 'dtse_space'}:
            policy = DtsePolicy
            policy_kwargs = dict(
                config=config,
                experiment_name=experiment_name,
                observation_type=observation_type
            )
            logging.info("Creating a DTSE agent (DtsePolicy)")
        
        else:
            raise ValueError(f"Invalid observation type: {observation_type}")

    # Initialize the agent
    agent = agent_class(
        policy=policy,
        env=env,
        verbose=1,
        tensorboard_log=None,
        policy_kwargs=policy_kwargs,
        seed=config.getint('Simulation', 'seed'),
        learning_rate=config.getfloat('RL-Training', 'learning_rate'),
        **agent_kwargs
    )

    logging.info(f"Created a new agent of type '{observation_type}' with policy '{policy}'")
    return agent

def create_dtse_agent(config: configparser.ConfigParser, env: DecentralizedGlosaEnv | CentralizedGlosaEnv, experiment_name: str, pre_training_path: Optional[str]) -> Union[MultiInputActorCriticPolicy, RawTrafficPolicy]:
    raise NotImplementedError

def create_trained_agent(record_config: configparser.ConfigParser, train_config: configparser.ConfigParser, env: DecentralizedGlosaEnv | CentralizedGlosaEnv, model_path=None):
    algorithm_class = get_algorithm_class(
        train_config.get('RL-Training', 'rl_agent'),
        dict_action_space=isinstance(env.action_space, spaces.Dict)
    )
    if model_path is None:
        model_path = os.path.join(record_config.get('Recording', 'model_path'), 'best_model', 'best_model')
    try:
        agent = algorithm_class.load(model_path, env=env)
    except:
        print('agent could not be loaded with env, probably due to different observation or action space')
        agent = algorithm_class.load(model_path)
    
    return agent


