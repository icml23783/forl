import os
import sys
import shutil
import logging
import argparse

import wandb
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList

from utilss.utils_ import (
    create_experiment_name,
    setup_logging,
    setup_sumo_dir,
    set_all_seeds,
    add_scenario_configs,
    add_prediction_configs,
    convert_to_interpreted_dict
)
from utilss.utils_ import read_config_file
from utilss.environment import create_environment
from utilss.agent import create_agent
from utilss.tl import get_tl_infos
from utilss.benchmark import run_benchmark
from utilss.callbacks import (
    SaveModelCallback,
    WandbLoggingCallback,
    PeriodicEvalCallback,
    LearningRateSchedulerCallback
)
from utilss.evaluation import Evaluator
from SUMO_gym.environment import SumoPhaseTlEnv


class Trainer:
    """
    Generic trainer for SUMO RL agent with optional prediction callbacks.
    """
    def __init__(self, prediction: bool = False, wandb: bool = False):
        self.prediction = prediction
        self.wandb = wandb
        self.config = read_config_file(os.path.join('configs', 'train.ini'))
        self.observation_type = self.config.get('RL-Training', 'observation_type')
        assert self.observation_type in ['raw', 'raw_encoder', 'feature', 'dtse', 'dtse_space'], \
            'Unsupported observation type'

        self._merge_observation_config()
        self.experiment_name = create_experiment_name(
            self.config,
            prefix='prediction' if self.prediction else None
        )
        self.config = add_scenario_configs(self.config)
        if self.prediction:
            self.config = add_prediction_configs(self.config)

        self._init_wandb()

        self.base_path = os.path.join('runs', self.observation_type)
        self._prepare_experiment_dir()

        self.sumo_path = setup_sumo_dir(
            self.config, self.experiment_name, base_path=self.base_path
        )
        self.traffic_light = self._get_traffic_light_info()

        self.log = setup_logging(
            self.experiment_name,
            base_path=self.base_path,
            level=logging.INFO
        )
        self.log.info(f'Starting experiment {self.experiment_name}')
        if self.prediction:
            self.log.info(f'Prediction is enabled with prediction horizon {self.config["prediction"]["horizon"]}')

    def _merge_observation_config(self):
        pre_path = self.config.get('pre-training', 'path')
        if pre_path and pre_path.lower() != 'none':
            pre_dir = os.path.dirname(pre_path)
            obs_cfg = os.path.join(pre_dir, f"{self.observation_type}_configs.ini")
        else:
            obs_cfg = os.path.join('configs', f"{self.observation_type}_configs.ini")

        observation_config = read_config_file(obs_cfg)
        self.config._sections.update(observation_config._sections)

    def _init_wandb(self):
        wandb_cfg = {
            k: v
            for sec in self.config._sections.values()
            if isinstance(sec, dict)
            for k, v in sec.items()
        }
        wandb.init(
            name=self.experiment_name,
            project=self.config.get('wandb', 'project'),
            config={**wandb_cfg, "prediction": self.prediction},
            monitor_gym=False,
            save_code=False,
            mode='disabled' if not self.wandb else 'online'
        )

    def _prepare_experiment_dir(self):
        experiment_base = os.path.join(self.base_path, self.experiment_name)
        if os.path.exists(experiment_base):
            shutil.rmtree(experiment_base)
        os.makedirs(experiment_base, exist_ok=True)

        shutil.copy(
            os.path.join('configs', 'train.ini'),
            os.path.join(experiment_base, 'train_config.ini')
        )
        shutil.copy(
            os.path.join('configs', f"{self.observation_type}_configs.ini"),
            os.path.join(experiment_base, f"{self.observation_type}_configs.ini")
        )
        if self.prediction:
            shutil.copy(
                os.path.join('configs', 'prediction.yaml'),
                os.path.join(experiment_base, 'prediction.yaml')
            )

    def _get_traffic_light_info(self):
        tl_phases, tl_indexes = get_tl_infos(
            self.sumo_path, tls_id='J2'
        )
        return {'J2': {
            'phases': tl_phases,
            'indexes': tl_indexes
        }}

    def _seed_and_benchmark(self):
        seed = self.config.getint('RL-Training', 'seed')
        bench_seed = 42

        self.config.set('RL-Training', 'seed', str(bench_seed))
        self.log.info(f'Setting benchmark seed to {bench_seed}')
        set_all_seeds(bench_seed)

        # self.benchmark_reward, self.indiv_bench = run_benchmark(
        #     self.config, self.traffic_light, self.sumo_path, self.experiment_name
        # )
        self.benchmark_reward = None
        self.indiv_bench = None

        self.config.set('RL-Training', 'seed', str(seed))
        set_all_seeds(seed)
        self.log.info(f'Restored training seed to {seed}')

    def _create_agent(self, env):
        pre = self.config.get('pre-training', 'path')
        if not self.prediction and pre and pre.lower() != 'none':
            self.log.info(f'Loading pre-trained model from {pre}')
            return PPO.load(pre, env=env)
        else:
            return create_agent(
                config=self.config,
                env=env,
                experiment_name=self.experiment_name,
                pre_training_path=pre,
                observation_type=self.observation_type,
            )

    def _make_callbacks(self, env_class, evaluator):
        cbs = [
            SaveModelCallback(
                check_freq=self.config.getint('RL-Training', 'eval_frequency'),
                log_dir=os.path.join(self.base_path, self.experiment_name)
            ),
            WandbLoggingCallback(
                log_dir=os.path.join(self.base_path, self.experiment_name)
            ),
            LearningRateSchedulerCallback(
                total_timesteps=self.config.getint('RL-Training', 'num_steps'),
                warmup_steps=self.config.getint('RL-Training', 'warmup_steps'),
                initial_lr=self.config.getfloat('RL-Training', 'learning_rate'),
                cosine_annealing=self.config.getboolean('RL-Training', 'cosine_annealing')
            ),
            PeriodicEvalCallback(
                env_class,
                self.config.getint('RL-Training', 'eval_frequency'),
                self.config,
                self.traffic_light,
                self.sumo_path,
                self.experiment_name,
                self.config.get('evaluation', 'start_times'),
                self.config.get('evaluation', 'v2x_penetration'),
                evaluator,
                predictive_agent=self.prediction,
                pre_evaluation=False
            )
        ]
        return CallbackList(cbs)

    def run(self):
        # Benchmark and seeding
        self._seed_and_benchmark()

        # Environment
        env = create_environment(
            config=self.config,
            traffic_light=self.traffic_light,
            sumo_path=self.sumo_path,
            experiment_name=self.experiment_name,
            env_class=SumoPhaseTlEnv,
            benchmark_reward=self.indiv_bench,
            create_predictions=self.prediction,
            debug=False
        )

        print(f'The env has the following action space: {env.action_space}')

        # Agent
        agent = self._create_agent(env)
        total_params = sum(
            p.numel() for p in agent.policy.parameters() if p.requires_grad
        )
        print(agent.policy)
        self.log.info(f'Agent has {total_params} trainable parameters')

        # Evaluator
        evaluator = Evaluator(
            'J2',
            create_video=self.config.getboolean('RL-Training', 'eval_create_video')
        )

        # Callbacks
        callbacks = self._make_callbacks(SumoPhaseTlEnv, evaluator)

        # Training
        agent.learn(
            total_timesteps=self.config.getint('RL-Training', 'num_steps'),
            callback=callbacks
        )

        # Final save
        agent.save(
            os.path.join(self.base_path, self.experiment_name, 'final_model')
        )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train RL traffic light agent')
    parser.add_argument(
        '--prediction',
        action='store_true',
        help='Enable the prediction of not only the next stap but also the next n steps based on the prediction horizon in the config'
    )
    parser.add_argument(
        '--wandb',
        action='store_true',
        help='Enable online wandb logging; will be logged to the project specified in the config'
    )
    args = parser.parse_args()
    # args.prediction = True
    trainer = Trainer(prediction=args.prediction, wandb=args.wandb)
    trainer.run()