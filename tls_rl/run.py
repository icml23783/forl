import os
import sys
import shutil
import argparse
import ast
import logging
from typing import Optional, List, Any

from SUMO_gym.environment import SumoPhaseTlEnv
from stable_baselines3 import PPO

from utilss.utils_ import (
    create_experiment_name,
    setup_logging,
    setup_sumo_dir,
    set_all_seeds,
    add_scenario_configs
)
from utilss.utils_ import read_config_file
from utilss.environment import create_environment
from utilss.agent import create_agent
from utilss.tl import get_tl_infos
from utilss.evaluation import Evaluator, evaluate_episode, EvaluationWriter
import time


class Runner:
    """
    Runner for evaluating agents in a SUMO RL environment.
    Supports 'rl' agents loading a PPO model or custom agents via factory.
    """
    def __init__(
        self,
        agent_type: str,
        rl_model_path: Optional[str] = None,
        custom_agent: Optional[Any] = None
    ):
        self.agent_type = agent_type
        assert self.agent_type == 'rl' or rl_model_path is None, 'RL model path required for rl agent'
        self.rl_model_path = rl_model_path
        self.custom_agent = custom_agent
        self.config = self._load_config()
        self.observation_type = self.config.get('RL-Training', 'observation_type')
        self.config = add_scenario_configs(self.config)
        
        if self.agent_type == 'rl':
            self.base_path = os.path.join(os.path.dirname(self.rl_model_path), 'test')
            os.makedirs(self.base_path, exist_ok=True)
        else:
            self.base_path = os.path.join('runs', self.agent_type, 'test')
            os.makedirs(self.base_path, exist_ok=True)

        self.sumo_path = setup_sumo_dir(
            self.config, base_path=self.base_path
        )
        self.traffic_light = self._get_traffic_light_info()
        self.log = setup_logging(base_path=self.observation_type, level=logging.INFO)
        self.log.info(f"Evaluating {self.agent_type} agent")

        self._seed()

        self.evaluator = Evaluator("J2", create_video=False)
        self.eval_writer = EvaluationWriter(
            self.base_path, self.config
        )

    def _load_config(self):
        if self.agent_type == 'rl' and self.rl_model_path:
            try:
                cfg_dir = os.path.dirname(self.rl_model_path)
                cfg = read_config_file(os.path.join(cfg_dir, 'train_config.ini'))
            except:
                cfg_dir = os.path.join(os.path.dirname(self.rl_model_path), 'generated_environment', os.listdir(os.path.join(os.path.dirname(self.rl_model_path), 'generated_environment'))[0])
                cfg = read_config_file(os.path.join(cfg_dir, 'train_config.ini'))
            obs_type = cfg.get('RL-Training', 'observation_type')
            obs_cfg = read_config_file(os.path.join(cfg_dir, f"{obs_type}_configs.ini"))
            cfg._sections.update(obs_cfg._sections)
        else:
            cfg = read_config_file(os.path.join('configs', 'train.ini'))
        return cfg

    def _get_traffic_light_info(self):
        phases, idxs = get_tl_infos(self.sumo_path, tls_id="J2")
        return {"J2": {'phases': phases, 'indexes': idxs}}

    def _seed(self):
        seed = self.config.getint('RL-Training', 'seed')
        set_all_seeds(seed)
        self.log.info(f"Set random seed to {seed}")

    def _load_agent(self, env: SumoPhaseTlEnv):
        if self.agent_type == 'rl':
            assert self.rl_model_path, 'RL model path required'
            self.log.info(f"Loading RL model from {self.rl_model_path}")
            return PPO.load(self.rl_model_path, env=env)
        else:
            # dynamic factory for other agent types
            return create_agent(self.agent_type, self.config, env)

    def run_evaluation(self):
        # parse eval parameters
        start_times = ast.literal_eval(self.config.get('evaluation', 'start_times'))
        v2x_rates = ast.literal_eval(self.config.get('evaluation', 'v2x_penetration'))
        start_times = start_times if isinstance(start_times, list) else [start_times]
        v2x_rates = v2x_rates if isinstance(v2x_rates, list) else [v2x_rates]

        for t in start_times:
            for v in v2x_rates:
                self.log.info(f"Evaluating at start {t}, v2x {v}")
                summary, _, video = evaluate_episode(
                    agent = self.rl_model_path,
                    env_class = SumoPhaseTlEnv,
                    config = self.config,
                    traffic_light = self.traffic_light,
                    sumo_path = self.sumo_path,
                    experiment_name = 'test',
                    random_traffic = False,
                    iter = t,
                    v2x_penetration = v,
                    evaluator=self.evaluator,
                    path_prefix=self.observation_type,
                )
                self.eval_writer.write_evaluation(summary, 0, f'{t}_{v}', video_name=video)
        self.log.info("Finished all evaluations")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run evaluation of a trained SUMO RL agent')
    parser.add_argument('--agent_type', choices=['rl', 'fixed', 'actuated'], help='Type of agent to run', default='rl')
    parser.add_argument('--rl_model_path', type=str, help='Path to RL model .zip for rl agent', required=True)
    args = parser.parse_args()

    runner = Runner(agent_type=args.agent_type, rl_model_path=args.rl_model_path)
    runner.run_evaluation()