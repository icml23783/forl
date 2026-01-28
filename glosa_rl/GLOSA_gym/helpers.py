import cProfile
import configparser
import datetime
import logging
import os
import pstats
import random
import shutil
import time
from lxml import etree as ET
import zipfile
from typing import Union, Optional
import ast
from xml.dom.minidom import parseString
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import torch
import yaml
from stable_baselines3.common.utils import set_random_seed
from sumolib import checkBinary

import libsumo as traci
from GLOSA_gym.emissions import bev, ice


class Timer:
    def __init__(self, experiment_name):
        self.profiler = cProfile.Profile()
        self.profiler.enable()
        self.path = os.path.join('glosa_rl/runs', experiment_name, 'profile_stats.prof')
    
    def stop(self):
        self.profiler.disable()
        stats = pstats.Stats(self.profiler)
        stats.dump_stats(self.path)

def ensure_traci_closed():
        if traci.isLoaded():
            traci.close()


def create_zip(folder_path, zip_path):
    """
    Creates a zip archive of a folder.

    :param folder_path: path to the folder to be zipped
    :param zip_path: path to the output zip archive
    """
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zip_file:
        for root, dirs, files in os.walk(folder_path):
            for file in files:
                zip_file.write(os.path.join(root, file))


def check_display():
    """
    Checks if the display is available.

    :return: True if the display is available, False otherwise
    """
    try:
        import matplotlib.pyplot as plt
        plt.figure()
        plt.close()
        return True
    except:
        return False


def load_dict_from_csv(path):
    return pd.read_csv(path, index_col=0).to_dict()


def create_experiment_name(config: configparser.ConfigParser):
    """
    Creates a unique experiment name based on the configuration. 
    If wandb,name is not None, it will be used as the experiment name just the datetime will be appended.

    :param config: configuration object
    :return: experiment name
    """
    # declare the experiment name
    if config.get('wandb', 'name') != 'None':
        experiment_name = f"{config.get('wandb', 'name')}_{datetime.datetime.fromtimestamp(int(time.time())).strftime('%m-%d-%H-%M-%S')}"
    else:
        experiment_name = f"{datetime.datetime.fromtimestamp(int(time.time())).strftime('%m-%d-%H-%M-%S')}"  
    return experiment_name

def prepare_experiment_dir(
    mode: str,
    experiment_name: str,
    config_path: str,
    observation_type: Optional[str] = None,
    centralized: Optional[bool] = None,
    rl_agent_config_path: Optional[str] = None,
    rl_training_config_path: Optional[str] = None,
    observation_path: Optional[str] = None,
    pretrained_agent_path: Optional[str] = None,
    classic_config_path: Optional[str] = None,
    base_path: str = "glosa_rl/runs"
) -> None:
    """
    Create experiment folder, copy config files and record initialization path.
    """
    def make_dir(path):
        if os.path.exists(path):
            shutil.rmtree(path)
        os.makedirs(path, exist_ok=True)
    if mode == 'rl':
        dst = os.path.join(base_path, 'rl', 'centralized' if centralized else 'decentralized', observation_type, experiment_name)
        make_dir(dst)
        if pretrained_agent_path is not None:
            shutil.copy(pretrained_agent_path, os.path.join(dst, 'pre_trained_model.zip'))
            with open(os.path.join(dst, 'pretrained_agent_path.txt'), 'w') as f:
                f.write(pretrained_agent_path)
    elif mode == 'classic':
        dst = os.path.join(base_path, 'classic', experiment_name)
        make_dir(dst)
    elif mode == 'normal':
        dst = os.path.join(base_path, 'normal', experiment_name)
        make_dir(dst)
    else:
        raise ValueError(f"Invalid mode: {mode}")

    # copy base configs
    if config_path is not None:
        shutil.copy(config_path, os.path.join(dst, 'glosa_config.ini'))
    if rl_agent_config_path is not None:
        shutil.copy(rl_agent_config_path, os.path.join(dst, 'rl_agent.ini'))
    if rl_training_config_path is not None:
        shutil.copy(rl_training_config_path, os.path.join(dst, 'rl_training.ini'))
    if observation_path is not None:
        shutil.copy(observation_path, os.path.join(dst, f"{observation_type}_config.ini"))
    if classic_config_path is not None:
        shutil.copy(classic_config_path, os.path.join(dst, 'classic_config.ini'))
    return dst


def setup_sumo_dir(
    config: configparser.ConfigParser,
    base_path: Optional[str] = None
) -> str:
    """
    Copy and prepare SUMO configuration, network, and route files for an experiment.

    This creates two SUMO config files: one for evaluation and one for training,
    adjusting file references as needed.

    Args:
        config: Parsed configuration with simulation settings.
        base_path: Base directory under which to create the SUMO folder.

    Returns:
        The path to the prepared SUMO directory.
    """
    sumo_path = os.path.join(base_path, 'sumo')
    os.makedirs(sumo_path, exist_ok=True)

    # Copy network and base route
    net_file = config.get('Simulation', 'net_file')
    route_file = config.get('Simulation', 'route_file')
    shutil.copy(
        os.path.join('glosa_rl', 'sumo_sim', 'nets', net_file),
        os.path.join(sumo_path, 'net.net.xml')
    )
    shutil.copy(
        os.path.join('glosa_rl', 'sumo_sim', 'routes', route_file),
        os.path.join(sumo_path, 'base.rou.xml')
    )

    # In the random traffic case, prepare the sumo files for the random traffic and the specified traffic demands
    if config.getboolean('Simulation', 'random_traffic'):
        traffic_demands = ast.literal_eval(config.get('Evaluation', 'traffic_demands'))
        for traffic_demand in traffic_demands:
            create_random_traffic(sumo_path, f'evaluation_{traffic_demand}.rou.xml', traffic_demand, config.getint('Simulation', 'episode_length'), config.getint('Simulation', 'inflow_time'))
    else:
        shutil.copy(os.path.join('glosa_rl', 'sumo_sim', 'nets', net_file),
                    os.path.join(sumo_path, f'evaluation.net.xml')
                    )

    return sumo_path


def set_all_seeds(seed):
    """
    Sets all seeds for reproducibility.
    The seed additionally needs to be set when initializing the agent as well as the sumo simulation

    :param seed: seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    set_random_seed(seed, using_cuda=torch.cuda.is_available())


def setup_logging(base_path: str, level=logging.INFO):
    log_dir = os.path.join(base_path, 'logs')
    os.makedirs(log_dir, exist_ok=True)

    log_file = os.path.join(log_dir, 'log.txt')

    logger = logging.getLogger('experiment_logger')
    logger.setLevel(level)
    logger.propagate = False  # Prevent logs from bubbling up to root

    # Remove existing handlers
    while logger.hasHandlers():
        logger.removeHandler(logger.handlers[0])

    # File handler
    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
    logger.addHandler(file_handler)

    # Console handler (explicit flush)
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
    console_handler.flush = lambda: os.sys.stdout.flush()  # Ensure immediate output
    logger.addHandler(console_handler)

    return logger


def zeros_observation(space):
    """
    Creates an observation with zeros matching the observation space structure,
    handling nested Dict and Tuple spaces recursively.

    Args:
        space (gym.Space): The observation space.

    Returns:
        Zero-filled observation matching the observation space.
    """
    if isinstance(space, gym.spaces.Box):
        # For Box spaces, create a numpy array of zeros with the same shape and dtype
        return np.zeros(space.shape, dtype=space.dtype)
    elif isinstance(space, gym.spaces.Discrete):
        # For Discrete spaces, return zero (or any valid discrete value)
        return 0
    elif isinstance(space, gym.spaces.MultiDiscrete):
        # For MultiDiscrete, create zeros with the same shape
        return np.zeros(space.shape, dtype=space.dtype)
    elif isinstance(space, gym.spaces.MultiBinary):
        # For MultiBinary, create zeros with the number of bits
        return np.zeros(space.n, dtype=space.dtype)
    elif isinstance(space, gym.spaces.Dict):
        # For Dict spaces, recursively create zero observations for each subspace
        return {key: zeros_observation(subspace) for key, subspace in space.spaces.items()}
    elif isinstance(space, gym.spaces.Tuple):
        # For Tuple spaces, recursively create zero observations for each subspace
        return tuple(zeros_observation(subspace) for subspace in space.spaces)
    else:
        raise NotImplementedError(f"Zero observation not implemented for space type {type(space)}")

def create_random_traffic(
    sumo_path: str,
    target_route_file: str,
    traffic_demand: int,
    duration: int,
    inflow_time: int,
    seed: int | None = None,
) -> None:
    """
    Appends per-vehicle entries, each on a single line:
      <vehicle id="veh_0" ... />
    and keeps inline child routes (if you add any) on one line as well:
      <vehicle ...><route edges="..."/></vehicle>
    No pretty-printer; we control newlines via .tail.
    """
    seed = 42
    rng = np.random.default_rng(seed)

    sumo_path = Path(sumo_path)
    src = sumo_path / "base.rou.xml"
    dst = sumo_path / target_route_file

    if dst.exists():
        dst.unlink()
    shutil.copy2(src, dst)

    tree = ET.parse(dst)
    root = tree.getroot()
    if root.tag != "routes":
        raise ValueError(f"Root must be <routes>, got <{root.tag}>")

    # collect named routes
    route_ids = [r.get("id") for r in root.findall("route")]
    if not route_ids:
        raise ValueError("No <route id='...'> in base.rou.xml")

    sim_window = duration + inflow_time
    total_vehicles = int(round(sim_window / 3600.0 * traffic_demand))
    if total_vehicles <= 0:
        tree.write(dst, encoding="utf-8", xml_declaration=True)
        return

    # Ensure the file has a newline after <routes> start
    if root.text is None:
        root.text = "\n"

    # Ensure a blank line between definitions and vehicles
    # (i.e., after the last <route> or <vType>)
    defs = [e for e in list(root) if e.tag in {"vType", "vTypeDistribution", "route", "routeDistribution"}]
    if defs:
        # set exactly one blank line after the last definition
        defs[-1].tail = ("\n\n")

    # sorted random depart times
    start_times = rng.integers(0, sim_window, size=total_vehicles)
    start_times.sort()

    for i, depart in enumerate(start_times):
        v = ET.SubElement(root, "vehicle")
        # attributes appear in the order we set them:
        v.set("id", f"veh_{i:06d}")
        v.set("type", "standard_car")
        v.set("route", rng.choice(route_ids))  # use named route
        v.set("depart", str(int(depart)))
        v.set("departLane", "best")
        v.set("departSpeed", "max")
        # one vehicle per line:
        v.tail = "\n"

    # Single write; no pretty printers
    tree.write(dst, encoding="utf-8", xml_declaration=True)
    

def randomize_traffic(sumo_path: str, target_route_file: str, training_enter_std: int = 0) -> None:
    """
    Randomizes the departure times of vehicles in the SUMO route file for training purposes.

    Args:
        sumo_path (str): The path to the SUMO directory containing the route files.
        training_enter_std (Union[int, float]): The standard deviation for the normal distribution used to adjust departure times.

    Returns:
        None
    """
    input_route_file = os.path.join(sumo_path, 'base.rou.xml')
    target_route_file = os.path.join(sumo_path, target_route_file)
    if os.path.exists(target_route_file):
        os.remove(target_route_file)
    shutil.copy(input_route_file, target_route_file)

    tree = ET.parse(target_route_file)
    root = tree.getroot()

    if training_enter_std > 0:
        for vehicle in root.findall('vehicle'):
            depart_time = float(vehicle.get('depart'))
            adjusted_time = depart_time + np.random.normal(0, training_enter_std)
            vehicle.set('depart', str(max(0, adjusted_time)))  # Ensure non-negative departure time

    tree.write(target_route_file)

def set_sumo_begin_time(sumo_path: str, begin_time: int, simulation_time: int = 3600) -> None:
    """
    Sets the begin time for the SUMO simulation.

    Args:
        sumo_path (str): The path to the SUMO directory containing the route files.
        begin_time (int): The begin time for the SUMO simulation.
        simulation_time (int): The duration of the SUMO simulation.
    """
    sumo_cfg = os.path.join(sumo_path, 'config.sumocfg')
    tree = ET.parse(sumo_cfg)
    root = tree.getroot()

    root.find('time').set('begin', str(begin_time))
    root.find('time').set('end', str(begin_time + simulation_time))
    tree.write(sumo_cfg)

def add_vehicle_to_route_file(
    route_file: str, 
    vehicle_id: str, 
    route: str, 
    depart_time: int, 
    intervention: bool = False
) -> None:
    """
    Adds a vehicle to a SUMO route file by inserting a <vehicle> element with the specified attributes and route.
    The new vehicle is placed in the XML file according to its departure time to maintain chronological order.

    Args:
        route_file (str): The path to the SUMO route file.
        vehicle_id (str): The ID of the vehicle.
        route (str): The route of the vehicle.
        depart_time (int): The departure time of the vehicle.
        intervention (bool): Whether the vehicle is an intervention vehicle. which means that it will spawn not at the beginning of teh route file but at a random position within the lane.
    """
    tree = ET.parse(route_file)
    root = tree.getroot()

    # set the vehicle attributes
    vehicle = ET.Element('vehicle')
    vehicle.set('id', vehicle_id)
    vehicle.set('type', 'standard_car')
    vehicle.set('depart', str(depart_time))
    vehicle.set('departLane', 'free')
    vehicle.set('departSpeed', 'max')
    if intervention:
        distance = np.random.randint(0, 500) # TODO: make this a parameter
        vehicle.set('departPos', str(distance))
    route_element = ET.Element('route')
    route_element.set('edges', route)
    vehicle.append(route_element)

    # Add ego vehile to the routes if no other vehcile is already in the route file and insert it after the vType
    if len(root.findall('vehicle')) == 0:
        root.append(vehicle)
        tree.write(route_file)
        return

    # We need to insert the added vehicle at the correct position within the route file
    for i, other_vehicle in enumerate(root.findall('vehicle')):
        if float(other_vehicle.get('depart')) >= depart_time:
            root.insert(i + 13, vehicle) # TODO: find the correct position automatically
            break
    tree.write(route_file)  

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

def add_scenario_configs(config: configparser.ConfigParser) -> configparser.ConfigParser:
    """
    Integrates scenario-specific configurations into the main configuration.

    This function reads the scenario configurations from a YAML file and updates
    the provided configuration object with these settings. It ensures that the
    scenario specified in the configuration is valid and that the start and end
    times are within the allowed range for the scenario.

    Args:
        config (configparser.ConfigParser): The main configuration object to be updated.

    Returns:
        configparser.ConfigParser: The updated configuration object with scenario-specific settings.
    """
    # Load scenario configurations from the YAML file
    with open(os.path.join('glosa_rl', 'configs', 'simulation_configurations.yaml'), 'r') as file:
        simulation_configs = yaml.safe_load(file)

    # Validate the scenario and its time constraints
    scenario = config.get('Simulation', 'szenario')
    assert scenario in simulation_configs, f"Scenario '{scenario}' not found in configuration."

    # Update the main configuration with scenario-specific settings
    for key, value in simulation_configs[scenario].items():
        if isinstance(value, str):
            config.set('Simulation', key, value)
        else: 
            config.set('Simulation', key, str(value))

    return config


if __name__ == "__main__":
    print("Can not execute as main module")
    exit()
else:
    log = logging.getLogger("__main__." + __name__)


def read_config_file(config_file_path: str):
    config = configparser.ConfigParser()
    config.read(config_file_path)
    return config
