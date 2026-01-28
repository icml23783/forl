import os
import sys
import shutil
import argparse
import logging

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
    setup_sumo_dir
)

"""
We refer to TLS x GLOSA as the integration of GLOSA and the trffic light controller with the communication of the upcoming traffic light phases.
I.e. the traffic light agent predicts the upcoming traffic light phases and communicates those to the GLOSA agent.
the TLS agent can communicate with three kind of signals:
    - Determinisitc forecast of what the future traffic light phases will be
    - Prabililistic forecast of what the future traffic light phases will be
    - Intermediate representation of the TLS agent (i.e. hooked vector from a specific layer of the TLS agent)

For the training, we iteratively train the TLS agent and the GLOSA agent in their respective environment till they converge to a stable policy.
"""


class GlosaXTlsTrainer:
    def __init__(self, glosa_config: str, rl_config: str, tls_x_glosa_config: str):
        """
        Initialize by loading configs, merging sections, setting up experiment.

        Args:
            glosa_config: Path to GLOSA base config INI.
            rl_config: Path to RL-specific config INI.
            tls_x_glosa_config: Path to TLS x GLOSA specific config INI.
        """
        # Load and merge base and RL configs
        self.config = read_config_file(glosa_config)
        rl_cfg = read_config_file(rl_config)
        self.config._sections.update(rl_cfg._sections)

        # Determine and validate observation type
        self.observation_type = self.config.get('RL-Agent', 'observation_type')
        assert self.observation_type in ['feature', 'raw_encoder'], \
            f'Invalid observation type: {self.observation_type}'

        # Merge observation-specific settings
        self._merge_observation_config()

        # Add TLS x GLOSA specific config
        tls_cfg = read_config_file(tls_x_glosa_config)
        self.config._sections.update(tls_cfg._sections)

        # Create experiment name and initialize WandB
        self.experiment_name = create_experiment_name(self.config)
        self._init_wandb()

        # Scenario-specific config
        self.config = add_scenario_configs(self.config)

        # Prepare directories and SUMO
        self.base_path = os.path.join('glosa_x_tls', self.observation_type)
        self._prepare_experiment_dir()
        self.sumo_path = setup_sumo_dir(self.config, self.experiment_name, base_path=self.base_path)

        # Setup logging
        self.log = setup_logging(self.experiment_name, base_path=self.base_path, level=logging.INFO)
        self.log.info(f'Starting experiment {self.experiment_name}')

    def _merge_observation_config(self) -> None:
        """
        Load and merge the observation-type-specific config file.
        """
        pre = self.config.get('RL-Training', 'initialization')
        if pre.lower() != 'none':
            obs_path = os.path.join(os.path.dirname(pre), f"{self.observation_type}_config.ini")
        else:
            obs_path = os.path.join('configs', f"{self.observation_type}_config.ini")
        obs_conf = read_config_file(obs_path)
        self.config._sections.update(obs_conf._sections)

    def _init_wandb(self) -> None:
        """
        Initialize Weights & Biases run with current config.
        """
        wb_cfg = {k: v for sec in self.config._sections.values() if isinstance(sec, dict) for k, v in sec.items()}
        wandb.init(
            name=self.experiment_name,
            project=self.config.get('wandb', 'project'),
            config=wb_cfg,
            monitor_gym=False,
            save_code=False,
            mode='disabled'
        )

    def _prepare_experiment_dir(self) -> None:
        """
        Create experiment directory and copy config files.
        """
        dst = os.path.join(self.base_path, self.experiment_name)
        if os.path.exists(dst):
            shutil.rmtree(dst)
        os.makedirs(dst, exist_ok=True)

        # Copy config INIs
        shutil.copy('configs/glosa_config.ini', os.path.join(dst, 'glosa_config.ini'))
        shutil.copy('configs/rl_config.ini', os.path.join(dst, 'rl_config.ini'))
        obs_file = f"{self.observation_type}_config.ini"
        pre = self.config.get('RL-Training', 'initialization')
        src = os.path.join(os.path.dirname(pre), obs_file) if pre.lower() != 'none' else os.path.join('configs', obs_file)
        shutil.copy(src, os.path.join(dst, obs_file))

    def _make_callbacks(self, env) -> list:
        """
        Build training callbacks list.

        Args:
            env: Environment instance for evaluation callbacks.

        Returns:
            List of callback objects.
        """
        evaluator = Evaluator(self.config)
        bench = self.benchmark_reward
        return [
            LearningRateSchedulerCallback(
                total_timesteps=self.config.getint('RL-Training', 'num_steps'),
                warmup_steps=self.config.getint('RL-Training', 'warmup_steps'),
                initial_lr=self.config.getfloat('RL-Training', 'learning_rate'),
                cosine_annealing=self.config.getboolean('RL-Training', 'cosine_annealing')
            ),
            SaveModelCallback(
                check_freq=self.config.getint('RL-Training', 'save_model_freq'),
                log_dir=os.path.join(self.base_path, self.experiment_name)
            ),
            WandbLoggingCallback(log_dir=os.path.join(self.base_path, self.experiment_name)),
            PeriodicEvalCallback(
                eval_env=env,
                eval_freq=self.config.getint('RL-Training', 'eval_freq'),
                config=self.config,
                sumo_path=self.sumo_path,
                experiment_name=self.experiment_name,
                eval_starttimes=self.config.get('Evaluation', 'starttimes'),
                eval_v2x_penetrations=self.config.get('Evaluation', 'v2x_penetrations'),
                evaluator=evaluator,
                benchmark_reward=bench
            ),
            AgentPolicyUpdaterCallback(
                env=env,
                save_dir=os.path.join(self.base_path, self.experiment_name),
                update_frequency=self.config.getint('RL-Training', 'ma_update_frequency')
            )
        ]

    def run(self) -> None:
        """
        Execute benchmark, reset seeds, build env/agent, and train.
        """
        # Benchmark seeding
        orig = self.config.getint('Simulation', 'seed')
        self.config.set('Simulation', 'seed', '42')
        self.log.info('Setting benchmark seed to 42')
        set_all_seeds(42)
        # self.benchmark_reward, indiv = run_benchmark(self.config, self.sumo_path, self.experiment_name, mode='normal')
        self.benchmark_reward = None
        indiv = None

        # Restore seed
        self.config.set('Simulation', 'seed', str(orig))
        set_all_seeds(orig)
        self.log.info(f'Restored training seed to {orig}')

        # Choose env class
        centralized = self.config.getboolean('Simulation', 'centralized', fallback=False)
        penetration = self.config.getfloat('Multi_Agent', 'max_penetration_rate')
        env_class = CentralizedGlosaEnv if centralized else DecentralizedGlosaEnv

        # Create environment
        glosa_env = create_environment(
            config=self.config,
            sumo_path=self.sumo_path,
            experiment_name=self.experiment_name,
            env_class=env_class,
            benchmark_reward=indiv,
            tls_x_glosa=True,
            debug=True
        )

        # Create agent
        glosa_agent = create_agent(
            config=self.config,
            env=glosa_env,
            experiment_name=self.experiment_name,
            pre_training_path=self.config.get('RL-Training', 'initialization'),
            pre_training_reset=self.config.getboolean('RL-Training', 'initialization_reset'),
            observation_type=self.observation_type
        )

        # Train with callbacks
        callbacks = self._make_callbacks(glosa_env)
        glosa_agent.learn(total_timesteps=self.config.getint('RL-Training', 'num_steps'), callback=callbacks)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train TLS x GLOSA RL agent')
    parser.add_argument('--glosa_config', default='configs/glosa_config.ini')
    parser.add_argument('--rl_config', default='configs/rl_config.ini')
    parser.add_argument('--tls_x_glosa_config', default='configs/tls_x_glosa_config.ini')
    args = parser.parse_args()

    trainer = GlosaXTlsTrainer(args.glosa_config, args.rl_config, args.tls_x_glosa_config)
    trainer.run()