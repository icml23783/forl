from argparse import Namespace
from collections.abc import Iterable
from typing import Iterator, Optional, Tuple, Union
import logging

import gymnasium as gym

logger = logging.getLogger('training')


def get_iterator(args: Namespace) -> Tuple[Optional[str], Optional[Iterator]]:
    """
    Return (param_name, iterator) for exactly one sweep arg set on ``args``.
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
        "gamma": args.gamma,
    }

    chosen = [(k, v) for k, v in candidates.items() if v is not None]

    if len(chosen) == 0:
        return None, None

    if len(chosen) > 1:
        raise ValueError(
            f"At most one iterator may be set; got {len(chosen)}: {[k for k, _ in chosen]}"
        )

    name, value = chosen[0]
    if isinstance(value, (str, bytes)):
        raise TypeError(f"{name} must be a non-string iterable or a scalar.")
    iterator = iter(value) if isinstance(value, Iterable) else iter([value])
    return name, iterator


def _is_continuous(env_or_space: Union[str, gym.Space]) -> bool:
    """
    Check whether the action space is continuous (Box).

    Args:
        env_or_space: Either a Gym environment ID string or a gym.Space instance.

    Returns:
        True if the action space is continuous (Box), False otherwise.
    """
    if isinstance(env_or_space, str):
        try:
            env = gym.make(env_or_space)
            cont = isinstance(env.action_space, gym.spaces.Box)
            env.close()
            return cont
        except gym.error.Error:
            logger.warning(f"Could not create environment '{env_or_space}', defaulting to discrete.")
            return False
    else:
        return isinstance(env_or_space, gym.spaces.Box)
