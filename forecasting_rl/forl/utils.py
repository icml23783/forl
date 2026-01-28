from argparse import Namespace
from collections.abc import Iterable
import logging
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.utils import create_environment
from forecasting_rl.forl.wrappers import PredictionWrapper
from typing import Callable, Optional

import sys
import json
from tls_rl.SUMO_gym.environment import VehiclesBehaveAsGlosaWrapper


def setup_logging(experiment_dir: str, test: bool = False) -> logging.Logger:
    '''Set up logging to both file and console.'''
    logger = logging.getLogger('training')
    logger.setLevel(logging.INFO)

    # File handler
    if test:
        log_file = os.path.join(experiment_dir, 'test.log')
    else:
        log_file = os.path.join(experiment_dir, 'training.log')
    fh = logging.FileHandler(log_file)
    fh.setLevel(logging.INFO)

    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)

    # Formatter
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


def make_prediction_env(env_id: str,
                        forecast_horizon: int,
                        direct_penalty: bool,
                        forecasting_penalty: float,
                        forecasting_penalty_decay: float,
                        add_predictions_to_state: bool,
                        forecasting_penalty_delay: int,
                        seed: int = 42,
                        test: bool = False,
                        tls_env_generator: Optional[Callable] = None,
                        rank: int = 0,
                        experiment_dir: str = None,
                        record_video: bool = False,
                        manipulate_state_fraction: float = 0.0,
                        **kwargs):
    '''Create and return a new environment instance wrapped with PredictionWrapper.'''
    def _init():
        if env_id == "tls":
            base = tls_env_generator._create_env(rank)
        else:
            base = create_environment(env_id, manipulate_state_fraction=manipulate_state_fraction)
            base.reset(seed=seed+rank)
            base.action_space.seed(seed+rank)
            base.observation_space.seed(seed+rank)
        env = PredictionWrapper(base, forecast_horizon,
                                forecasting_penalty,
                                forecasting_penalty_decay,
                                forecasting_penalty_delay,
                                add_predictions_to_state,
                                direct_penalty)
        if env_id == "tls" and kwargs['all_configs/glosa_active']:
            # wrap the env additonally in the VehiclesBehaveAsGlosaWrapper
            env = VehiclesBehaveAsGlosaWrapper(
                env,
                glosa_type=kwargs['all_configs/glosa_type'],
                glosa_path=kwargs['all_configs/glosa_path'],
                forecasting_type=kwargs['all_configs/forecasting_type'],
                sap_path=kwargs['all_configs/sap_path']
            )
        return env

    if test:
        if env_id == "tlss":
            base = tls_env_generator._create_env(rank)
        else:
            base = create_environment(env_id, record_video=record_video, save_dir=f'{experiment_dir}/videos', manipulate_state_fraction=manipulate_state_fraction)
        base.reset(seed=seed)
        base.action_space.seed(seed)
        base.observation_space.seed(seed)
        env = PredictionWrapper(base, forecast_horizon,
                                forecasting_penalty,
                                forecasting_penalty_decay,
                                forecasting_penalty_delay,
                                add_predictions_to_state,
                                direct_penalty)
        if 'all_configs/glosa_active' in kwargs:
            if env_id == "tls" and kwargs['all_configs/glosa_active']:
                # wrap the env additonally in the VehiclesBehaveAsGlosaWrapper
                env = VehiclesBehaveAsGlosaWrapper(
                    env,
                    glosa_type=kwargs['all_configs/glosa_type'],
                    glosa_path=kwargs['all_configs/glosa_path'],
                    forecasting_type=kwargs['all_configs/forecasting_type'],
                    sap_path=kwargs['all_configs/sap_path']
                )
        return env
    return _init


def get_iterator(args: Namespace):
    """
    Return (param_name, iterator) for exactly one sweep arg set on `args`.
    If all candidates are None, returns (None, None) meaning: no sweep.
    Raises if more than one candidate is set.

    Candidates can be:
      - an iterable of values to sweep (e.g., [0.9, 0.95, 0.99])
      - a scalar (treated as single-item iterator)
    Strings/bytes are rejected as iterables.
    """
    candidates = {
        "forecast_horizon": args.forecast_horizon,
        "add_predictions_to_state": args.add_predictions_to_state,
        "forecasting_penalty": args.forecasting_penalty,
        "forecasting_penalty_decay": args.forecasting_penalty_decay,
        "forecasting_penalty_delay": args.forecasting_penalty_delay,
        "forecasting_loss_weight": args.forecasting_loss_weight,
        "gamma": args.gamma,
    }

    chosen = [(k, v) for k, v in candidates.items() if v is not None]

    if len(chosen) == 0:
        # no sweep configured
        return None, None

    if len(chosen) > 1:
        raise ValueError(
            f"At most one iterator may be set; got {len(chosen)}: {[k for k, _ in chosen]}"
        )

    name, value = chosen[0]

    if isinstance(value, (str, bytes)):
        raise TypeError(f"{name} must be a non-string iterable or a scalar.")

    # Treat non-string iterables as sweeps; otherwise wrap scalar/bool
    iterator = iter(value) if isinstance(value, Iterable) else iter([value])
    return name, iterator

def do_configs_match(pre_trained_agent: str, configs: dict):
    keys_to_ignore = ['group_name', 'seed', 'total_timesteps', 'timestamp', 'pre_trained_agent', 'total timesteps', 'glosa_active', 'glosa_type']
    # configs are changed to "{f'all_configs/{k}': v for k, v in configs.items()}" bring this back first
    configs = {k.replace('all_configs/', ''): v for k, v in configs.items() if k != 'pre_trained_agent'}

    # load the pre-trained agent configs
    with open(os.path.join(pre_trained_agent, 'config.json'), 'r') as f:
        pre_trained_agent_configs = json.load(f)
    for key, value in configs.items():
        if key not in keys_to_ignore:
            if value != pre_trained_agent_configs[key]:
                return False
    return True