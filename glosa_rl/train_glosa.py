import os
import sys
import shutil
import argparse
import logging

import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import wandb
from GLOSA_gym.environment import DecentralizedGlosaEnv, CentralizedGlosaEnv
from GLOSA_gym.environment_utils import create_environment
from GLOSA_gym.agent_utils import create_agent
from GLOSA_gym.benchmark import run_benchmark
from GLOSA_gym.callbacks import (
    LearningRateSchedulerCallback,
    SaveModelCallback,
    WandbLoggingCallback,
    PeriodicEvalCallback,
    AgentPolicyUpdaterCallback
)
from GLOSA_gym.evaluator import Evaluator
from GLOSA_gym.helpers import (
    read_config_file,
    create_experiment_name,
    add_scenario_configs,
    set_all_seeds,
    setup_logging,
    setup_sumo_dir,
    prepare_experiment_dir
)
from GLOSA_gym.tls_x_glosa import TlsXGlosaWrapper
# CONSTANTS
BENCHMARK_SEED = 42

class GlosaTrainer:
    """
    Trainer for GLOSA RL agents with support for single, decentralized multi-agent and centralized multi-agent environments.
    """
    def __init__(self, config_path: str, rl_agent_config_path: str, rl_training_config_path: str, wandb: bool = False, pretrained_agent_path: str = None, debug: bool = False):
        """
        Initialize trainer by loading and merging configurations, setting up experiment folder and logging.

        Args:
            config_path: Path to GLOSA config INI file.
            rl_agent_config_path: Path to RL agent config INI file.
            rl_training_config_path: Path to RL training config INI file.
            wandb: Whether to use wandb logging.
            pretrained_agent_path: Path to pretrained agent.
            debug: Whether to enable debug mode.
        """
        # load and merge configs
        self.debug = debug
        self.wandb = wandb  
        self.pretrained_agent_path = pretrained_agent_path
        if pretrained_agent_path is not None:
            config_path = os.path.join(os.path.dirname(os.path.dirname(pretrained_agent_path)), 'glosa_config.ini')
            rl_agent_config_path = os.path.join(os.path.dirname(os.path.dirname(pretrained_agent_path)), 'rl_agent.ini')
        else:
            config_path = os.path.join('glosa_rl', 'configs', 'glosa_config.ini')
            rl_agent_config_path = os.path.join('glosa_rl', 'configs', 'rl_agent.ini')
        rl_training_config_path = os.path.join('glosa_rl', 'configs', 'rl_training.ini')
        tls_x_glosa_config_path = os.path.join('glosa_rl', 'configs', 'tls_x_glosa_config.ini')
        self.config = read_config_file(config_path)
        rl_agent_cfg = read_config_file(rl_agent_config_path)
        rl_training_cfg = read_config_file(rl_training_config_path)
        tls_x_glosa_cfg = read_config_file(tls_x_glosa_config_path)
        self.config._sections.update(rl_agent_cfg._sections)
        self.config._sections.update(rl_training_cfg._sections)
        self.config._sections.update(tls_x_glosa_cfg._sections)
        # determine observation type and validate
        self.observation_type = self.config.get('RL-Agent', 'observation_type')
        assert self.observation_type in ['feature', 'raw_encoder'], \
            f'Invalid observation type: {self.observation_type}'
        if pretrained_agent_path is not None:
            self.observation_path = os.path.join(os.path.dirname(os.path.dirname(pretrained_agent_path)), f"{self.observation_type}_config.ini")
        else:
            self.observation_path = os.path.join('glosa_rl', 'configs', f"{self.observation_type}_config.ini")
        self.config._sections.update(read_config_file(self.observation_path)._sections)

        # create experiment name
        self.experiment_name = create_experiment_name(self.config)

        # initialize wandb
        self._init_wandb()

        # apply scenario-specific settings
        self.config = add_scenario_configs(self.config)

        # prepare directories and copies
        base_dir = prepare_experiment_dir(mode='rl', centralized=self.config.getboolean('Simulation', 'centralized', fallback=False),
                               experiment_name=self.experiment_name,
                               config_path=config_path,
                               observation_type=self.observation_type,
                               rl_agent_config_path=rl_agent_config_path,
                               rl_training_config_path=rl_training_config_path,
                               observation_path=self.observation_path,
                               pretrained_agent_path=self.pretrained_agent_path)

        # setup SUMO files
        self.sumo_path = setup_sumo_dir(self.config, base_path=base_dir)

        # logging
        self.log = setup_logging(base_path=base_dir, level=logging.INFO)
        self.log.info(f'Starting experiment {self.experiment_name}')

    def _init_wandb(self) -> None:
        """
        Initialize Weights & Biases run with merged configuration.
        """
        wb_cfg = {k: v for sec in self.config._sections.values() if isinstance(sec, dict) for k, v in sec.items()}
        wandb.init(
            name=self.experiment_name,
            project=self.config.get('wandb', 'project'),
            config=wb_cfg,
            monitor_gym=False,
            save_code=False,
            mode='disabled' if not self.wandb else 'online'
        )

    def _make_callbacks(self, env) -> list:
        """
        Create and return a list of callbacks for training.

        Args:
            env: The training environment instance, used by some callbacks.
        Returns:
            List of callback instances.
        """
        callbacks = [
            LearningRateSchedulerCallback(
                total_timesteps=self.config.getint('RL-Training', 'num_steps'),
                warmup_steps=self.config.getint('RL-Training', 'warmup_steps'),
                initial_lr=self.config.getfloat('RL-Training', 'learning_rate'),
                cosine_annealing=self.config.getboolean('RL-Training', 'cosine_annealing')
            ),
            SaveModelCallback(
                check_freq=self.config.getint('RL-Training', 'save_model_freq'),
                log_dir=os.path.join(os.path.dirname(self.sumo_path))
            ),
            WandbLoggingCallback(log_dir=os.path.dirname(self.sumo_path)),
            AgentPolicyUpdaterCallback(
                env=env,
                save_dir=os.path.join(os.path.dirname(self.sumo_path)),
            )
        ]
        if not self.debug:
            callbacks.append(PeriodicEvalCallback(
                eval_env=env,
                eval_freq=self.config.getint('RL-Training', 'eval_freq'),
                config=self.config,
                sumo_path=self.sumo_path,
                experiment_name=self.experiment_name,
                eval_starttimes=self.config.get('Evaluation', 'starttimes'),
                eval_v2x_penetrations=self.config.get('Evaluation', 'v2x_penetrations'),
                evaluator=Evaluator(self.config),
                benchmark_reward=self.benchmark_rewards
            ))
        return callbacks
    
    def run(self) -> None:
        """
        Execute benchmark, seed reset, environment, agent creation, and training.
        """
        # seed and benchmark
        orig_seed = self.config.getint('Simulation', 'seed')
        self.config.set('Simulation', 'seed', str(BENCHMARK_SEED))
        self.log.info(f'Setting benchmark seed to {BENCHMARK_SEED}')
        set_all_seeds(BENCHMARK_SEED)

        self.benchmark_rewards = run_benchmark(
             self.config, self.sumo_path, self.experiment_name, agent_type='normal'
        )

        self.config.set('Simulation', 'seed', str(orig_seed))
        set_all_seeds(orig_seed)
        self.log.info(f'Restored training seed to {orig_seed}')

        # select environment class
        env_class = CentralizedGlosaEnv if self.config.getboolean('Simulation', 'centralized', fallback=False) else DecentralizedGlosaEnv
        add_ego = env_class == DecentralizedGlosaEnv

        # create environment
        env = create_environment(
            config=self.config,
            sumo_path=self.sumo_path,
            experiment_name=self.experiment_name,
            env_class=env_class,
            benchmark_reward=self.benchmark_rewards,
            debug=self.debug,
            add_ego=add_ego, 
            tls_x_glosa=self.config.getboolean('TLSxGLOSA', 'rl_tls')
        )

        # create agent
        agent = create_agent(
            config=self.config,
            env=env,
            experiment_name=self.experiment_name,
            pre_training_path=self.pretrained_agent_path,
            pre_training_reset=True,
            observation_type=self.observation_type
        )

        # train with callbacks
        callbacks = [callback for callback in self._make_callbacks(env) if callback is not None]
        agent.learn(total_timesteps=self.config.getint('RL-Training', 'num_steps'), callback=callbacks)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train GLOSA RL agent')
    parser.add_argument('--wandb', action='store_true', help='Enable wandb logging', default=False)
    parser.add_argument('--pretrained_agent_path', type=str, help='Path to pretrained agent (.zip file)', default=None)
    parser.add_argument('--glosa_config', type=str, help='Path to GLOSA config INI file', default='configs/glosa_config.ini')
    parser.add_argument('--rl_agent_config', type=str, help='Path to RL config INI file', default='configs/rl_agent.ini')
    parser.add_argument('--rl_training_config', type=str, help='Path to RL training config INI file', default='configs/rl_training.ini')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    args = parser.parse_args()
    args.debug = False
    trainer = GlosaTrainer(args.glosa_config, args.rl_agent_config, args.rl_training_config, args.wandb, args.pretrained_agent_path, args.debug)
    trainer.run()