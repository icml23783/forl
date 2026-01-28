import os
import shutil
import logging
import xml.etree.ElementTree as ET
from typing import Optional, Union, List

import numpy as np
import ast
from stable_baselines3 import PPO

from SUMO_gym.environment import SumoPhaseTlEnv
from utilss.agent import create_agent
from utilss.utils_ import read_config_file
from utilss.environment import create_environment
from utilss.evaluation import Evaluator, evaluate_episode, EvaluationWriter
from utilss.tl import get_tl_infos
from utilss.utils_ import (
    create_experiment_name,
    setup_logging,
    setup_sumo_dir,
    set_all_seeds,
    add_scenario_configs,
    add_prediction_configs
)
from utilss.prediction import TlsPredictionInterpreter


def prediction_run(rl_model_path: str):
    config = read_config_file(os.path.join(os.path.dirname(rl_model_path), 'train_config.ini'))
    observation_type = config.get('RL-Agent', 'observation_type')
    observation_config = read_config_file(os.path.join(os.path.dirname(rl_model_path), f'{observation_type}_configs.ini'))
    config._sections.update(observation_config._sections)
    # add the scenario configs to the config
    config = add_scenario_configs(config)
    # add the prediction config to the config
    config = add_prediction_configs(config) 
    
    # create the folder structure for the experiment and copy the config file
    if os.path.exists(os.path.join('tmp', 'prediction')):
        shutil.rmtree(os.path.join('tmp', 'prediction'))
    os.makedirs(os.path.join('tmp', 'prediction'))
    if rl_model_path is not None:
        # Save the RL model path to a text file for reference
        with open(os.path.join('tmp', 'prediction', 'model_path.txt'), 'w') as f:
            f.write(rl_model_path)
        shutil.copy(os.path.join(os.path.dirname(rl_model_path), 'train_config.ini'), os.path.join('tmp', 'prediction', 'train_config.ini'))
        shutil.copy(os.path.join(os.path.dirname(rl_model_path), f'{observation_type}_configs.ini'), os.path.join('tmp', 'prediction', f'{observation_type}_configs.ini'))

    # copy the sumo files to the experiment folder and setup the sumo path
    sumo_path = setup_sumo_dir(config, 'prediction', base_path='tmp')

    # extract the tl information from the sumo files
    tl_phases, tl_indexes = get_tl_infos(sumo_path, tls_id=config.get('simulation', 'intersection'))
    traffic_light = {config.get('simulation', 'intersection'): {'phases': tl_phases, 'indexes': tl_indexes}}

    # Configure logging
    log = setup_logging('prediction', base_path='tmp', level=logging.INFO)
    log.info(f'Starting experiment prediction')

    # Seed the experiment
    seed = config.getint('RL-Training', 'seed')
    set_all_seeds(seed)

    # create the environment
    env_class = SumoPhaseTlEnv
    env = create_environment(
        config=config,
        traffic_light=traffic_light,
        base_path='tmp',
        sumo_path=sumo_path,
        experiment_name='prediction',
        env_class=env_class,
        benchmark_reward=None,
        create_predictions=True,
        debug=True
    )

    # load the agent
    agent = PPO.load(rl_model_path)

    # create the prediction interpreter
    prediction_interpreter = TlsPredictionInterpreter(config)

    eval_starttimes = ast.literal_eval(config.get('evaluation', 'start_times'))

    for start_time in eval_starttimes:
        obs, _ = env.reset(**{'start_time': start_time, 'v2x_penetration': 1.0})
        done = False
        step = 0
        while not done: 
            action, _ = agent.predict(obs)
            upcoming_phases = prediction_interpreter.get_upcoming_phases(action)
            print(upcoming_phases)
            obs, reward, done, truncated, info = env.step(action)
            step += 1
            print(f"\rStep: {step}", end="")   


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--rl_model_path', type=str, required=True, help='Path to RL model .zip')
    args = parser.parse_args()
    prediction_run(rl_model_path=args.rl_model_path)