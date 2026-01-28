import os
import shutil
import time
import datetime
import logging
import random
import configparser
from lxml import etree as ET
from typing import Optional, Dict, Any

import ast
import gymnasium as gym
import numpy as np
import torch
import yaml
from stable_baselines3.common.utils import set_random_seed
from sumolib import checkBinary
import json


def set_all_seeds(seed: int) -> None:
    """
    Set random seeds across random, NumPy, PyTorch, and Stable-Baselines3 for reproducibility.

    Args:
        seed: The seed value to use.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    set_random_seed(seed, using_cuda=torch.cuda.is_available())


def setup_sumo_dir(
    config: configparser.ConfigParser,
    experiment_name: Optional[str] = None,
    base_path: Optional[str] = None
) -> str:
    """
    Copy and prepare SUMO configuration, network, and route files for an experiment.

    This creates two SUMO config files: one for evaluation and one for training,
    adjusting file references as needed.

    Args:
        config: Parsed configuration with simulation settings.
        experiment_name: Unique name of the experiment.
        base_path: Base directory under which to create the SUMO folder.

    Returns:
        The path to the prepared SUMO directory.
    """
    sumo_path = os.path.join(base_path, experiment_name, 'sumo') if experiment_name else os.path.join(base_path, 'sumo')
    os.makedirs(sumo_path, exist_ok=True)

    # Copy network and base route
    net_file = config.get('simulation', 'net_file')
    route_file = config.get('simulation', 'route_file')
    shutil.copy(
        os.path.join("tls_rl", "sumo_sim", "nets", net_file),
        os.path.join(sumo_path, 'net.net.xml')
    )
    shutil.copy(
        os.path.join("tls_rl", "sumo_sim", "routes", route_file),
        os.path.join(sumo_path, 'base.rou.xml')
    )

    # In the random traffic case, prepare the sumo files for the random traffic and the specified traffic demands
    if config.getboolean('simulation', 'random_traffic'):
        traffic_demands = ast.literal_eval(config.get('evaluation', 'traffic_demands'))
        for traffic_demand in traffic_demands:
            create_random_traffic(sumo_path, f'evaluation_{traffic_demand}.rou.xml', traffic_demand, config.getint('simulation', 'episode_length'), config.getint('simulation', 'inflow_time'))
    else:
        shutil.copy(os.path.join('sumo_sim', 'nets', net_file),
                    os.path.join(sumo_path, f'evaluation.net.xml')
                    )

    return sumo_path


def configure_sumo(
    sumo_path: str,
    net_file: str,
    route_file: str,
    begin_time: int,
    seed: int,
    max_steps: int = 3600,
    gui: bool = False, 
    step_length: int = 1
) -> list:
    """
    Configure and return the command to run a SUMO simulation.

    Args:
        sumo_path (str): Path to the SUMO model directory.
        net_file (str): Name of the network file.
        route_file (str): Name of the route file.
        begin_time (int): Simulation start time.
        seed (int): Random seed for the simulation.
        max_steps (int, optional): Maximum number of simulation steps. Defaults to 3600.
        gui (bool, optional): Whether to run SUMO with GUI. Defaults to False.
        step_length (int, optional): Length of each simulation step in seconds. Defaults to 1.

    Returns:
        list: Command to execute the SUMO simulation.
    """
    sumo_binary = checkBinary('sumo') if not gui else checkBinary('sumo-gui')

    # Construct the SUMO command
    sumo_cmd = [
        sumo_binary,
        "-n", os.path.join(sumo_path, net_file),
        "-r", os.path.join(sumo_path, route_file),
        "--no-step-log", "true",
        "--waiting-time-memory", str(max_steps),
        "--step-length", str(step_length),
        "--xml-validation", "never",
        "--start", "--quit-on-end",
        "--begin", str(begin_time),
        "-W",
        "--seed", str(seed)
    ]

    return sumo_cmd


def create_recording_name(config: configparser.ConfigParser) -> str:
    """
    Generate a recording identifier based on the model path in config.

    Args:
        config: Parsed configuration containing 'Recording' section.

    Returns:
        A unique recording name string.
    """
    base = config.get('Recording', 'model_path').rstrip('/')
    name = os.path.basename(base)
    return f"recording_{name}"


def create_experiment_name(
    config: configparser.ConfigParser,
    prefix: Optional[str] = None
) -> str:
    """
    Build a timestamped experiment name including observation type and optional run prefix.

    Args:
        config: Parsed configuration with 'RL-Training' and 'wandb' sections.
        run: If True, prefix with 'run_'.

    Returns:
        Experiment name string.
    """
    obs = config.get('RL-Training', 'observation_type')
    wandb_name = config.get('wandb', 'name')
    timestamp = datetime.datetime.now().strftime('%m-%d-%H-%M-%S')
    base = f"{obs}_{wandb_name}_{timestamp}" if wandb_name != 'None' else f"{obs}_{timestamp}"
    return f"{prefix}_{base}" if prefix else base


def setup_logging(
    experiment_name: Optional[str] = None,
    base_path: Optional[str] = None,
    level: int = logging.INFO
) -> logging.Logger:
    """
    Configure a logger that writes to console and a file under base_path/experiment_name.

    Args:
        experiment_name: Name used for log directory.
        base_path: Directory in which to create experiment folder.
        level: Logging level.

    Returns:
        Configured Logger instance.
    """
    log_dir = os.path.join(base_path, experiment_name) if experiment_name else base_path
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, 'log.txt')

    logger = logging.getLogger('experiment_logger')
    logger.setLevel(level)
    logger.propagate = False
    # Clear existing handlers
    for h in list(logger.handlers):
        logger.removeHandler(h)

    fmt = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    fh = logging.FileHandler(log_file)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    return logger


def validate_config(config: configparser.ConfigParser) -> None:
    """
    Ensure that incompatible RL training flags are not both enabled.

    Args:
        config: Parsed configuration with 'RL-Training' section.

    Raises:
        ValueError: If both multistep and multi_learn are True.
    """
    multi = config.getboolean('RL-Training', 'multistep')
    learn = config.getboolean('RL-Training', 'multi_learn')
    if multi and learn:
        raise ValueError('Only one of multistep or multi_learn may be enabled')


def zeros_observation(space: gym.Space) -> Any:
    """
    Generate a zero-valued observation matching the given Gym space structure.

    Supports Box, Discrete, MultiDiscrete, MultiBinary, Dict, and Tuple spaces.

    Args:
        space: Gymnasium observation space.

    Returns:
        Zero observation in same format as space.
    """
    from gymnasium.spaces import Box, Discrete, MultiDiscrete, MultiBinary, Dict, Tuple

    if isinstance(space, Box):
        return np.zeros(space.shape, dtype=space.dtype)
    if isinstance(space, Discrete):
        return 0
    if isinstance(space, MultiDiscrete):
        return np.zeros(space.shape, dtype=space.dtype)
    if isinstance(space, MultiBinary):
        return np.zeros(space.n, dtype=space.dtype)
    if isinstance(space, Dict):
        return {k: zeros_observation(s) for k, s in space.spaces.items()}
    if isinstance(space, Tuple):
        return tuple(zeros_observation(s) for s in space.spaces)
    raise NotImplementedError(f"Zero observation not implemented for {type(space)}")


def flatten_dict_to_list(d: Dict[Any, Any]) -> list:
    """
    Flatten nested dictionaries whose leaves are lists into a single list of values.

    Args:
        d: Nested dictionary with list leaves.

    Returns:
        Combined list of all elements from leaf lists.
    """
    flat = []
    def _recurse(x):
        if isinstance(x, dict):
            for v in x.values(): _recurse(v)
        elif isinstance(x, list):
            flat.extend(x)
        else:
            raise ValueError(f"Unexpected type {type(x)}; expected dict or list")
    _recurse(d)
    return flat


def unwrap_env(env: Any) -> Any:
    """
    Unwrap stable_baselines3 VecEnv wrappers to retrieve the base environment.

    Args:
        env: Wrapped environment (VecMonitor, SubprocVecEnv, etc.).

    Returns:
        The underlying gym environment.
    """
    from stable_baselines3.common.vec_env import VecMonitor, SubprocVecEnv

    if isinstance(env, VecMonitor):
        return unwrap_env(env.venv)
    if isinstance(env, SubprocVecEnv):
        return unwrap_env(env.envs[0])
    return env


def add_scenario_configs(
    config: configparser.ConfigParser,
    path: Optional[str] = None
) -> configparser.ConfigParser:
    """
    Merge scenario-specific settings from YAML into main config's 'simulation' section.

    Args:
        config: Main configuration to update.
        path: Optional path to YAML file; defaults to 'configs/simulation_configurations.yaml'.

    Returns:
        The updated configuration object.
    """
    yaml_path = path or os.path.join("tls_rl", "configs", "simulation_configurations.yaml")
    with open(yaml_path) as f:
        sims = yaml.safe_load(f)

    scenario = config.get('simulation', 'szenario')
    assert scenario in sims, f"Unknown scenario {scenario}"

    for k, v in sims[scenario].items():
        config.set('simulation', k, str(v))
    return config


def add_prediction_configs(
    config: configparser.ConfigParser,
    path: str, 
) -> configparser.ConfigParser:
    """
    Attach prediction settings from YAML into a 'prediction' section of config.

    Args:
        config: Main configuration to update.
        path: path to yaml or json file.

    Returns:
        Updated configuration including 'prediction' section.
    """
    if path.endswith('.yaml'):
        with open(path) as f:
            preds = yaml.safe_load(f)
    elif path.endswith('.json'):
        with open(path) as f:
            preds = json.load(f)
    else:
        raise ValueError(f"Unsupported file type: {path}")
    if 'prediction' not in config.sections():
        config.add_section('prediction')
    for k, v in preds.items():
        config.set('prediction', k, str(v))
    return config


def convert_to_interpreted_dict(str_dict: Dict[str, str]) -> Dict[str, Any]:
    """
    Safely parse string values in a dict into Python literals using AST.

    Args:
        str_dict: Mapping of keys to string-encoded Python literals.

    Returns:
        Dict with values converted to Python objects.
    """
    return {k: ast.literal_eval(v) if ("_" or "," or "None") not in k else v for k, v in str_dict.items()}

def convert_integers(str_dict: Dict[str, str]) -> Dict[str, Any]:
    """
    Convert string values in a dict to integers where possible, otherwise keep original value.
    """
    result = {}
    for k, v in str_dict.items():
        try:
            result[k] = int(v)
        except (ValueError, TypeError):
            result[k] = v
    return result

def create_random_traffic(
    sumo_path: str,
    target_route_file: str, 
    traffic_demand: int,
    duration: int,
    inflow_time: int
) -> None:
    """
    Takes the base route file where the routes are defined and adds a total of traffic_demand vehicles to the route file which are generated with a uniform distribution.

    Args:
        sumo_path (str): The path to the SUMO directory containing the route files.
        target_route_file (str): The name of the target route file.
        traffic_demand (int): The total number of vehicles to be added to the route file.
        duration (int): The duration of the simulation.
        inflow_time (int): The time the simulation starts earlier than the begin time.
    """
    input_route_file = os.path.join(sumo_path, 'base.rou.xml')
    target_route_file = os.path.join(sumo_path, target_route_file)
    if os.path.exists(target_route_file):
        os.remove(target_route_file)
    shutil.copy(input_route_file, target_route_file)

    tree = ET.parse(target_route_file)
    root = tree.getroot()

    total_vehicles = int((duration + inflow_time) / 3600 * traffic_demand)
    min_start_time = 0
    max_start_time = duration + inflow_time
    start_times = np.random.randint(min_start_time, max_start_time, total_vehicles)
    start_times = np.sort(start_times)

    # Read the possible routes from the route file
    routes = []
    for route in root.findall('route'):
        routes.append(route.get('id'))
    
    # Create vehicle elements for each start time
    for i, start_time in enumerate(start_times):
        vehicle = ET.SubElement(root, 'vehicle')
        vehicle.set('id', f'veh_{i}')
        vehicle.set('type', 'standard_car')  # Using BEV as default vehicle type
        vehicle.set('route', np.random.choice(routes))
        vehicle.set('depart', str(start_time))
        vehicle.set('departLane', 'best')
        vehicle.set('departSpeed', 'max')

    tree.write(target_route_file, encoding='utf-8', xml_declaration=True, pretty_print=True)


def prepare_traffic(
    sumo_path: str,
    target_route_file: str,
    training_enter_std: float = 0.0
) -> None:
    """
    Copy and optionally jitter departure times in the SUMO base route for training.

    Args:
        sumo_path: Path containing 'base.rou.xml'.
        target_route_file: Filename for new route (e.g. 'training.rou.xml').
        training_enter_std: Standard deviation for normally distributed time jitter.
    """
    src = os.path.join(sumo_path, 'base.rou.xml')
    dst = os.path.join(sumo_path, target_route_file)
    if os.path.exists(dst):
        os.remove(dst)
    shutil.copy(src, dst)

    tree = ET.parse(dst)
    root = tree.getroot()
    if training_enter_std > 0:
        for veh in root.findall('vehicle'):
            d = float(veh.get('depart'))
            veh.set('depart', str(max(0.0, d + np.random.normal(0, training_enter_std))))
    tree.write(dst)


def set_sumo_begin_time(
    sumo_path: str,
    begin_time: int,
    end_time: int = 3600
) -> None:
    """
    Adjust the 'begin' and 'end' time attributes in a SUMO config file.

    Args:
        sumo_path: Directory containing 'config.sumocfg'.
        begin_time: Simulation start time.
        end_time: Simulation end time.
    """
    cfg = os.path.join(sumo_path, 'config.sumocfg')
    tree = ET.parse(cfg)
    root = tree.getroot()
    root.find('time').set('begin', str(begin_time))
    root.find('time').set('end', str(end_time))
    tree.write(cfg)


def read_config_file(config_file_path: str) -> configparser.ConfigParser:
    """
    Read and parse an INI-style configuration file into ConfigParser.

    Args:
        config_file_path: Path to '.ini' file.

    Returns:
        ConfigParser with loaded sections and values.
    """
    assert os.path.exists(config_file_path), f"Config file not found: {config_file_path}"
    config = configparser.ConfigParser()
    config.read(config_file_path)
    return config
