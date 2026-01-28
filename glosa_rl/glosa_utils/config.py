from typing import Any, Dict, Optional, Tuple, Type, TypeVar, Union

from stable_baselines3 import A2C, PPO, SAC
from stable_baselines3.common.on_policy_algorithm import OnPolicyAlgorithm
from stable_baselines3.ppo.ppo import PPO
from glosa_rl.glosa_utils.dict_ppo import PPOWithDictAction

# define the algorithm classes currently supported
algorithm_classes = {
    "PPO": {'base': PPO, 'dict_action': PPOWithDictAction},
    "SAC": {'base': SAC, 'dict_action': None},
    "A2C": {'base': A2C, 'dict_action': None}
}
def get_algorithm_class(algorithm_name: str, dict_action_space: bool = False) -> type[OnPolicyAlgorithm]:
    assert algorithm_name in algorithm_classes, f"Algorithm {algorithm_name} not supported"
    if dict_action_space:
        algo = algorithm_classes[algorithm_name]['dict_action']
    else:
        algo = algorithm_classes[algorithm_name]['base']
    assert algo is not None, f"Algorithm {algorithm_name} does not support dict action space"
    return algo


