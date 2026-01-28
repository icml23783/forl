import os
import sys
import shutil
import argparse
import logging

import wandb
from GLOSA_gym.environment import ImSUMOEnv
from GLOSA_gym.environment_utils import create_environment
from GLOSA_gym.agent_utils import create_agent
from GLOSA_gym.benchmark import run_benchmark
from GLOSA_gym.callbacks import (
    LearningRateSchedulerCallback,
    SaveModelCallback,
    WandbLoggingCallback,
    PeriodicEvalCallback
)
from GLOSA_gym.evaluator import Evaluator
from GLOSA_gym.helpers import (
    read_config_file,
    create_experiment_name,
    add_scenario_configs,
    set_all_seeds,
    setup_logging,
    setup_sumo_dir
)

"""
We refer to IM as a joint optimization of traffic light phases and vehicle speed advisories within a single agent.
I.e. the agent has an hybrid action space with one discrete action (traffic light phases) and n continuous actions (vehicle speed advisories).
"""


class ImTrainer:
    """
    Trainer for Intersection Management (IM) RL agents using ImSUMOEnv.
    """

    def __init__(self, im_config: str, rl_config: str):
        """
        Initialize the IM trainer by loading configs, merging sections, and
        setting up experiment directories, SUMO, and logging.

        Args:
            im_config: Path to intersection management config INI file.
            rl_config: Path to RL config INI file.
        """
        # Load base IM and RL configs
        self.config = read_config_file(im_config)
        rl_cfg = read_config_file(rl_config)
        self.config._sections.update(rl_cfg._sections)

        # Merge observation-specific settings (always raw_encoder for IM)
        self._merge_observation_config()

        # Create experiment name and initialize WandB
        self.experiment_name = create_experiment_name(self.config)
        self._init_wandb()

        # Scenario-specific tweaks
        self.config = add_scenario_configs(self.config)

        # Prepare directories and SUMO
        self.base_path = os.path.join('im', self.experiment_name)
        self._prepare_experiment_dir()
        self.sumo_path = setup_sumo_dir(self.config, self.experiment_name, base_path='im')

        # Configure logging
        self.log = setup_logging(self.experiment_name, base_path='im', level=logging.INFO)
        self.log.info(f'Starting IM experiment {self.experiment_name}')

    def _merge_observation_config(self) -> None:
        """
        Load and merge the fixed IM observation config (im_raw_encoder_config.ini).
        """
        # IM always uses raw_encoder observation
        obs_cfg = os.path.join('configs', 'im_raw_encoder_config.ini')
        obs_conf = read_config_file(obs_cfg)
        self.config._sections.update(obs_conf._sections)

    def _init_wandb(self) -> None:
        """
        Initialize a Weights & Biases run using the current config.
        """
        wb_cfg = {k: v for sec in self.config._sections.values() if isinstance(sec, dict) for k, v in sec.items()}
        wandb.init(
            name=self.experiment_name,
            project=self.config.get('wandb', 'project'),
            config=wb_cfg,
            mode=self.config.get('wandb', 'mode')
        )

    def _prepare_experiment_dir(self) -> None:
        """
        Create experiment directory under 'im' and copy relevant config files.
        """
        dst = os.path.join('im', self.experiment_name)
        if os.path.exists(dst):
            shutil.rmtree(dst)
        os.makedirs(dst, exist_ok=True)

        # Copy config files
        shutil.copy('configs/im_config.ini', os.path.join(dst, 'im_config.ini'))
        shutil.copy('configs/rl_config.ini', os.path.join(dst, 'rl_config.ini'))
        shutil.copy('configs/im_raw_encoder_config.ini', os.path.join(dst, 'im_raw_encoder_config.ini'))

    def _make_callbacks(self, env) -> list:
        """
        Build and return training callbacks.

        Args:
            env: The environment instance used for periodic evaluation.

        Returns:
            List of callback instances.
        """
        evaluator = Evaluator(self.config)
        return [
            # LearningRateSchedulerCallback(
            #     total_timesteps=self.config.getint('RL-Training', 'num_steps'),
            #     warmup_steps=self.config.getint('RL-Training', 'warmup_steps'),
            #     initial_lr=self.config.getfloat('RL-Training', 'learning_rate'),
            #     cosine_annealing=self.config.getboolean('RL-Training', 'cosine_annealing')
            # ),
            # SaveModelCallback(
            #     check_freq=self.config.getint('RL-Training', 'save_model_freq'),
            #     log_dir=os.path.join('im', self.experiment_name)
            # ),
            # WandbLoggingCallback(log_dir=os.path.join('im', self.experiment_name)),
            # PeriodicEvalCallback(
            #     eval_env=env,
            #     eval_freq=self.config.getint('RL-Training', 'eval_freq'),
            #     config=self.config,
            #     sumo_path=self.sumo_path,
            #     experiment_name=self.experiment_name,
            #     eval_starttimes=self.config.get('Evaluation', 'starttimes'),
            #     eval_v2x_penetrations=self.config.get('Evaluation', 'v2x_penetrations'),
            #     evaluator=evaluator,
            #     benchmark_reward=self.benchmark_reward
            # )
        ]

    def run(self) -> None:
        """
        Execute benchmarking, seed reset, environment creation, agent training.
        """
        # Benchmark seeding
        orig_seed = self.config.getint('Simulation', 'seed')
        self.config.set('Simulation', 'seed', '42')
        self.log.info('Setting benchmark seed to 42')
        set_all_seeds(42)
        #self.benchmark_reward, indiv = run_benchmark(self.config, self.sumo_path, self.experiment_name, mode='normal')
        indiv = None
        self.benchmark_reward = None

        # Restore training seed
        self.config.set('Simulation', 'seed', str(orig_seed))
        set_all_seeds(orig_seed)
        self.log.info(f'Restored training seed to {orig_seed}')

        # Choose IM environment mode
        mode = self.config.get('Intersection_Management', 'mode')
        if mode == 'central':
            env_class = ImSUMOEnv
        elif mode == 'split':
            raise NotImplementedError('Split mode not implemented')
        else:
            raise ValueError(f'Invalid IM mode: {mode}')

        # Create environment
        env = create_environment(
            config=self.config,
            sumo_path=self.sumo_path,
            experiment_name=self.experiment_name,
            env_class=env_class,
            benchmark_reward=indiv,
            debug=True
        )

        # Create agent
        agent = create_agent(
            config=self.config,
            env=env,
            experiment_name=self.experiment_name,
            pre_training_path=self.config.get('RL-Training', 'initialization'),
            pre_training_reset=self.config.getboolean('RL-Training', 'initialization_reset'),
            central_im=True
        )

        # Train with callbacks
        callbacks = self._make_callbacks(env)
        agent.learn(total_timesteps=self.config.getint('RL-Training', 'num_steps'), callback=callbacks)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train Intersection Management RL agent')
    parser.add_argument('--im_config', default='configs/im_config.ini', help='Path to IM config INI')
    parser.add_argument('--rl_config', default='configs/rl_config.ini', help='Path to RL config INI')
    args = parser.parse_args()

    trainer = ImTrainer(args.im_config, args.rl_config)
    trainer.run()
