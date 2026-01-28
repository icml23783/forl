from argparse import Namespace
from typing import Iterable

import gymnasium as gym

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
        "alpha": args.alpha,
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


def _make_base_env(env_id: str,
                   seed: int,
                   tls_env_generator=None,
                   rank: int = 0):
    if env_id == "tls" and tls_env_generator is not None:
        env = tls_env_generator._create_env(rank=rank)
        env.reset(seed=seed)
        return env
    elif "highway" in env_id:
        env = gym.make(env_id, config={
            "action": {"type": "ContinuousAction"},
        })
        env.reset(seed=seed)
        return env
    else:
        env = gym.make(env_id)
        env.reset(seed=seed)
        return env


def _is_continuous(env_id: str) -> bool:
    """
    Heuristic: use a temp env to probe the action_space type.
    Cache or improve if needed.
    """
    try:
        if "highway" in env_id:
            env = gym.make(env_id, config={
                               "action": {"type": "ContinuousAction"},
                           })
        else:
            env = gym.make(env_id)
        continuous = isinstance(env.action_space, gym.spaces.Box)
        env.close()
        return continuous
    except Exception:
        # For TLS/custom envs default to continuous=False unless known
        return False