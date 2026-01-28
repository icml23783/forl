"""Utility functions for creating and managing SUMO GLOSA environments.

This module provides functions to create and configure single and multi-process
SUMO environments for training and evaluation of GLOSA agents.
"""
import logging
import os
import shutil
from typing import Callable, Dict, List, Optional
import configparser

from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv as EvaluationDummyVecEnv
from stable_baselines3.common.vec_env import SubprocVecEnv, VecEnv
from stable_baselines3.common.vec_env.vec_monitor import VecMonitor as EvaluationVecMonitor

from GLOSA_gym.tls_x_glosa import TlsXGlosaWrapper

logger = logging.getLogger(__name__)


def create_environment(
    config: configparser.ConfigParser,
    sumo_path: str,
    experiment_name: str,
    env_class: Callable[..., VecEnv],
    benchmark_reward: Optional[Dict[str, float]] = None,
    tls_x_glosa: bool = False,
    add_ego: bool = False,
    debug: bool = False
) -> VecEnv:
    """Create a vectorized environment for training.
    
    This function creates multiple parallel environments for training,
    each with its own SUMO instance and configuration. If debug is True,
    it creates a single environment for easier debugging.
    
    Args:
        config: Configuration parameters for the environment
        sumo_path: Path to SUMO configuration files
        experiment_name: Name of the current experiment
        env_class: Environment class to instantiate (e.g., SumoGlosaEnv)
        benchmark_reward: Optional benchmark rewards for evaluation
        debug: Flag to indicate if debugging mode is enabled
        
    Returns:
        A vectorized environment wrapped with monitoring capabilities
    """
    if debug:
        logger.info("Debug mode enabled: Creating a single environment for easier debugging")
        env = make_env(
            env_num=1,
            config=config,
            sumo_path=sumo_path,
            env_class=env_class,
            experiment_name=experiment_name,
            benchmark_reward=benchmark_reward,
            tls_x_glosa=tls_x_glosa,
            add_ego=add_ego
        )()
        return env

    num_envs = config.getint('RL-Training', 'num_envs')
    logger.info(f"Creating {num_envs} parallel environments")
    if num_envs > 0:
        envs = [
            make_env(
                env_num=env_num,
                config=config,
                sumo_path=sumo_path,
                env_class=env_class,
                experiment_name=experiment_name,
                benchmark_reward=benchmark_reward,
                tls_x_glosa=tls_x_glosa,
                add_ego=add_ego
            )
            for env_num in range(num_envs)
        ]
        env = SubprocVecEnv(envs)
    else:
        envs = [
            make_env(
                env_num=0,
                config=config,
                sumo_path=sumo_path,
                env_class=env_class,
                experiment_name=experiment_name,
                benchmark_reward=benchmark_reward,
                tls_x_glosa=tls_x_glosa,
                add_ego=add_ego
            )
        ]
        env = EvaluationDummyVecEnv(envs)
    return env


def create_recording_env(
    process_num: int,
    config: configparser.ConfigParser,
    sumo_path: str,
    experiment_name: str,
    env_class: Callable[..., VecEnv],
    evaluator: Optional[Callable] = None,
    benchmark_reward: Optional[Dict[str, float]] = None,
) -> VecEnv:
    """Create a single environment instance for recording/evaluation.
    
    This function creates a single environment instance with recording capabilities,
    typically used for evaluation or demonstration purposes.
    
    Args:
        process_num: Unique identifier for this environment instance
        config: Configuration parameters for the environment
        sumo_path: Path to SUMO configuration files
        experiment_name: Name of the current experiment
        env_class: Environment class to instantiate
        evaluator: Optional evaluator object for assessment
        benchmark_reward: Optional benchmark rewards for evaluation
        
    Returns:
        A vectorized environment wrapped with evaluation monitoring
    """
    observation_type = config.get('RL-Agent', 'observation_type')
    
    envs = [
        make_env(
            env_num=process_num,
            config=config,
            sumo_path=sumo_path,
            env_class=env_class,
            experiment_name=experiment_name,
            evaluator=evaluator,
            benchmark_reward=benchmark_reward,
        )
    ]
    
    env = EvaluationDummyVecEnv(envs)
    monitor_path = os.path.join(os.path.dirname(sumo_path))
    env = EvaluationVecMonitor(env, monitor_path)
    return env


def make_env(
    env_num: int,
    config: configparser.ConfigParser,
    sumo_path: str,
    env_class: Callable[..., VecEnv],
    experiment_name: str,
    evaluator: Optional[Callable] = None,
    benchmark_reward: Optional[Dict[str, float]] = None,
    tls_x_glosa: bool = False,
    add_ego: bool = False,
) -> Callable[[], VecEnv]:
    """Create a callable that initializes a SUMO environment.
    
    This function returns a callable that creates and initializes a SUMO environment
    with the specified configuration. Each environment gets its own copy of the
    SUMO configuration files to avoid conflicts in parallel execution.
    
    Args:
        env_num: Unique identifier for this environment instance
        config: Configuration parameters for the environment
        sumo_path: Path to SUMO configuration files
        env_class: Environment class to instantiate
        experiment_name: Name of the current experiment
        evaluator: Optional evaluator object for assessment
        benchmark_reward: Optional benchmark rewards for evaluation
        
    Returns:
        A callable that creates and initializes a SUMO environment
    """
    def _init() -> VecEnv:
        """Initialize a new SUMO environment instance."""
        # Create a unique SUMO directory for this environment
        sumo_path_rank = f'{sumo_path}_{env_num}'
        try:
            os.makedirs(sumo_path_rank, exist_ok=True)
            
            # Copy SUMO configuration files
            if not os.path.exists(sumo_path):
                raise FileNotFoundError(f"SUMO configuration path not found: {sumo_path}")
                
            for filename in os.listdir(sumo_path):
                if not filename.startswith('.'):
                    src_file = os.path.join(sumo_path, filename)
                    dst_file = os.path.join(sumo_path_rank, filename)
                    try:
                        shutil.copy(src_file, dst_file)
                    except IOError as e:
                        logger.error(f"Failed to copy {src_file} to {dst_file}: {e}")
                        raise
            
            # Initialize environment
            env = env_class(
                config=config,
                sumo_path=sumo_path_rank,
                experiment_name=experiment_name,
                env_num=env_num,
                evaluator=evaluator,
                benchmark_reward=benchmark_reward,
                add_ego=add_ego
            )
            # Add tls_x_glosa wrapper if active
            if tls_x_glosa:
                env = TlsXGlosaWrapper(env, config)
            # Add a monitor wrapper to the environment
            monitor_dir = os.path.join(os.path.dirname(sumo_path), 'monitor_logs', f'env_{env_num}')
            os.makedirs(monitor_dir, exist_ok=True)
            env = Monitor(env, monitor_dir)
            return env
            
        except Exception as e:
            logger.error(f"Failed to initialize environment {env_num}: {e}")
            # Clean up partially created directory
            if os.path.exists(sumo_path_rank):
                try:
                    shutil.rmtree(sumo_path_rank)
                except Exception as cleanup_error:
                    logger.warning(f"Failed to clean up {sumo_path_rank}: {cleanup_error}")
            raise
    
    return _init
