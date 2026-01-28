import os
import ast
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from typing import Optional
from agents.glosa_agent_factory import AgentFactory
from GLOSA_gym.evaluator import evaluate_episode, Evaluator, EvaluationWriter
from GLOSA_gym.helpers import add_scenario_configs, create_experiment_name, setup_logging, set_all_seeds, setup_sumo_dir, prepare_experiment_dir
from GLOSA_gym.helpers import read_config_file

import argparse

def run(agent_type: str, rl_model_path: Optional[str] = None):
    assert rl_model_path is not None if agent_type == 'rl' else True, 'rl_model_path is required for rl agents'
    if agent_type == 'rl':
        # in the case of rl, we use all the configs from the rl_model_path
        config_path = os.path.join(os.path.dirname(rl_model_path), 'glosa_config.ini')
        rl_agent_config_path = os.path.join(os.path.dirname(rl_model_path), 'rl_agent.ini')
        config = read_config_file(config_path)
        rl_agent_cfg = read_config_file(rl_agent_config_path)
        config._sections.update(rl_agent_cfg._sections)
        observation_type = config.get('RL-Agent', 'observation_type')
        observation_path = os.path.join(os.path.dirname(rl_model_path), f'{observation_type}_config.ini')
        observation_cfg = read_config_file(observation_path)
        config._sections.update(observation_cfg._sections) 

    elif agent_type == 'classic' or agent_type == 'normal':
        config_path = os.path.join('glosa_rl', 'configs', 'glosa_config.ini')
        classic_config_path = os.path.join('glosa_rl', 'configs', 'classic_config.ini')
        config = read_config_file(config_path)
        classic_config = read_config_file(classic_config_path)
        config._sections.update(classic_config._sections)
        rl_agent_config_path = os.path.join('glosa_rl', 'configs', 'rl_agent.ini')
        rl_agent_cfg = read_config_file(rl_agent_config_path)
        config._sections.update(rl_agent_cfg._sections)
        observation_type = config.get('RL-Agent', 'observation_type')
        observation_path = os.path.join('glosa_rl', 'configs', f'{observation_type}_config.ini')
        observation_cfg = read_config_file(observation_path)
        config._sections.update(observation_cfg._sections)
        
    else:
        config_path = os.path.join('glosa_rl', 'configs', 'glosa_config.ini')
        config = read_config_file(config_path)
        rl_agent_cfg = read_config_file(rl_agent_config_path)
        config._sections.update(rl_agent_cfg._sections)
        rl_agent_config_path = os.path.join('glosa_rl', 'configs', 'rl_agent.ini')
        rl_agent_cfg = read_config_file(rl_agent_config_path)
        config._sections.update(rl_agent_cfg._sections)
        observation_type = config.get('RL-Agent', 'observation_type')
        observation_path = os.path.join(os.path.dirname(rl_model_path), f'{observation_type}_config.ini')
        observation_cfg = read_config_file(observation_path)
        config._sections.update(observation_cfg._sections)
    
    # add the tls_x_glosa config
    tls_x_glosa_config_path = os.path.join('glosa_rl', 'configs', 'tls_x_glosa_config.ini')
    tls_x_glosa_cfg = read_config_file(tls_x_glosa_config_path)
    config._sections.update(tls_x_glosa_cfg._sections)
    
    # create the experiment name
    experiment_name = f'evaluation_{create_experiment_name(config)}'

    # add the scenario-specific settings
    config = add_scenario_configs(config)

    # prepare directories and copies
    base_dir = prepare_experiment_dir(mode=agent_type, 
                            centralized=config.getboolean('Simulation', 'centralized', fallback=False),
                            experiment_name=experiment_name,
                            config_path=config_path,
                            observation_type=config.get('RL-Agent', 'observation_type') if agent_type == 'rl' else None,
                            rl_agent_config_path=rl_agent_config_path if agent_type == 'rl' else None,
                            rl_training_config_path=None,
                            observation_path=observation_path if agent_type == 'rl' else None,
                            pretrained_agent_path=rl_model_path if agent_type == 'rl' else None,
                            classic_config_path=classic_config_path if agent_type == 'classic' else None,
                            base_path=os.path.join(os.path.dirname(config.get('tls_x_glosa', 'tls_agent_path')), 'tls_x_glosa'))
    
    set_all_seeds(42)
    
    # setup SUMO files
    sumo_path = setup_sumo_dir(config, base_path=base_dir)

    agent_factory = AgentFactory(agent_type=agent_type, rl_model_path=rl_model_path)
    agent = agent_factory.create()
    
    evaluator = Evaluator(config=config)

    evaluation_writer = EvaluationWriter(os.path.dirname(sumo_path), config)

    if config.getboolean('Simulation', 'random_traffic'):
        iter = ast.literal_eval(config.get('Evaluation', 'traffic_demands'))
    else:
        iter = ast.literal_eval(config.get('Evaluation', 'starttimes'))
    if isinstance(iter, int):
        iter = [iter]
    v2x_penetrations = ast.literal_eval(config.get('Evaluation', 'v2x_penetrations'))
    if isinstance(v2x_penetrations, int) or isinstance(v2x_penetrations, float):
        v2x_penetrations = [v2x_penetrations]
    for iter in iter:
        for v2x_penetration in v2x_penetrations:
            print(f'Evaluating at {iter} with {v2x_penetration}% v2x penetration')
            evaluation_summary = evaluate_episode(agent=agent,
                            config=config,
                            sumo_path=sumo_path,
                            experiment_name=experiment_name,
                            iter=iter,
                            v2x_penetration=v2x_penetration,
                            evaluator=evaluator,
                            benchmark_reward=None,
                            random_traffic=config.getboolean('Simulation', 'random_traffic'),
                            tls_x_glosa=True)
            print(f'Finished evaluation at {iter} with {v2x_penetration}% v2x penetration')
            evaluation_writer.write_evaluation(evaluation_summary, 0, (iter, v2x_penetration))
    print(f'Finished all evaluations')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run GLOSA evaluation')
    parser.add_argument('--agent_type', type=str, default='classic', choices=['classic', 'rl', 'normal'], 
                       help='Type of agent to evaluate (classic or rl)')
    parser.add_argument('--rl_model_path', type=str, default=None,
                       help='Path to RL model file (.zip) if using RL agent')
    parser.add_argument('--predicitve_tls_agent_path', type=str, default=None,
                       help='Path to predictive TLS agent file (.zip) used to control the traffic light and give Spat information to the GLOSA agent')
    args = parser.parse_args()
    args.agent_type = 'classic'
    run(agent_type=args.agent_type, rl_model_path=args.rl_model_path)
