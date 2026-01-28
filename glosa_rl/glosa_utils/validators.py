import configparser
import os

def validate_pretrained_similarity(config: configparser.ConfigParser, initialization_path: str) -> None:
    """
    Validates that the state "RL-Observation" as well as "RL-Network" are similar to the pretrained model.

    :param config: ConfigParser object containing the current configuration.
    :param initialization_path: Path to the pretrained model's configuration file.
    :raises ValueError: If the current config is not similar to the pretrained model.
    """
    # Load the pretrained model's configuration
    pretrained_config = configparser.ConfigParser()
    pretrained_config_path = os.path.join(initialization_path, 'config.ini')

    if not os.path.exists(pretrained_config_path):
        raise ValueError(f"Pretrained model configuration file not found at {pretrained_config_path}")

    pretrained_config.read(pretrained_config_path)

    # Sections to compare
    sections_to_compare = ['RL-Observation', 'RL_Network']

    for section in sections_to_compare:
        if section not in config or section not in pretrained_config:
            raise ValueError(f"Section '{section}' missing in either the current or pretrained configuration.")

        # Compare each option in the section
        for option in config.options(section):
            if option not in pretrained_config.options(section):
                raise ValueError(f"Option '{option}' in section '{section}' is missing in the pretrained configuration.")

            current_value = config.get(section, option)
            pretrained_value = pretrained_config.get(section, option)

            if current_value != pretrained_value:
                raise ValueError(
                    f"Mismatch in '{section}/{option}': "
                    f"current value '{current_value}' does not match pretrained value '{pretrained_value}'."
                )


def validate_config(config: configparser.ConfigParser) -> None:
    """
    Validates the config file by checking types and allowed values.
    
    :param config: ConfigParser object containing the configuration.
    :raises ValueError: If any configuration setting is invalid.
    """
    
    def validate_bool(section: str, option: str) -> None:
        if config.get(section, option) not in ['True', 'False']:
            raise ValueError(f"Invalid boolean value for {section}/{option}: {config.get(section, option)}")

    def validate_int(section: str, option: str, min_value=None, max_value=None) -> None:
        try:
            value = int(config.get(section, option))
            if (min_value is not None and value < min_value) or (max_value is not None and value > max_value):
                raise ValueError(f"Value for {section}/{option} must be between {min_value} and {max_value}")
        except ValueError:
            raise ValueError(f"Invalid integer value for {section}/{option}: {config.get(section, option)}")

    def validate_float(section: str, option: str, min_value=None, max_value=None) -> None:
        try:
            value = float(config.get(section, option))
            if (min_value is not None and value < min_value) or (max_value is not None and value > max_value):
                raise ValueError(f"Value for {section}/{option} must be between {min_value} and {max_value}")
        except ValueError:
            raise ValueError(f"Invalid float value for {section}/{option}: {config.get(section, option)}")

    def validate_str(section: str, option: str, allowed_values=None) -> None:
        value = config.get(section, option)
        if allowed_values and value not in allowed_values:
            raise ValueError(f"Invalid value for {section}/{option}: {value}. Must be one of {allowed_values}")

    def validate_list_of_int(section: str, option: str) -> None:
        value = config.get(section, option).split(',')
        
        # Check for spaces
        if any(' ' in v for v in value):
            raise ValueError(f"Invalid list for {section}/{option}: List contains spaces which are not allowed.")
        
        try:
            [int(v) for v in value]
        except ValueError:
            raise ValueError(f"Invalid list of integers for {section}/{option}: {config.get(section, option)}")


    def validate_list_of_float(section: str, option: str, min_value=None, max_value=None) -> None:
        value = config.get(section, option).split(',')
        
        # Check for spaces
        if any(' ' in v for v in value):
            raise ValueError(f"Invalid list for {section}/{option}: List contains spaces which are not allowed.")
        
        try:
            for v in value:
                f = float(v)
                if (min_value is not None and f < min_value) or (max_value is not None and f > max_value):
                    raise ValueError(f"Value for {section}/{option} must be between {min_value} and {max_value}")
        except ValueError:
            raise ValueError(f"Invalid list of floats for {section}/{option}: {config.get(section, option)}")

    
    # Validate [Simulation] section
    validate_str('Simulation', 'sumo_cfg')
    validate_bool('Simulation', 'gui')
    validate_bool('Simulation', 'ego_only')
    validate_str('Simulation', 'ego_route')  # Assuming any string is valid for ego_route
    validate_int('Simulation', 'base_starttime', min_value=0)
    validate_str('Simulation', 'vehicle_type', allowed_values=['ice', 'bev'])
    
    if config.get('Simulation', 'vehicle_type') == 'ice':
        validate_str('Simulation', 'ice_emissionclass', allowed_values=[
            'HBEFA4/PC_petrol_Euro-5', 'HBEFA4/PC_diesel_Euro-4',
            'HBEFA4/PC_petrol_Euro-4', 'HBEFA4/PC_diesel_Euro-5',
            'HBEFA3/PC_D_EU4', 'HBEFA3/PC_G_EU4', 'HBEFA3/PC_D_EU5',
            'HBEFA3/PC_G_EU5'
        ])

    # Validate [Evaluation] section
    validate_list_of_int('Evaluation', 'evaluation_timesteps')
    validate_list_of_float('Evaluation', 'evaluation_penetration_rates', min_value=0.0, max_value=1.0)

    # Validate [GLOSA_general] section
    validate_str('GLOSA_general', 'glosa_agent', allowed_values=['rl', 'classic'])
    validate_str('GLOSA_general', 'initialization')
    validate_bool('GLOSA_general', 'full_initialization')
    validate_str('GLOSA_general', 'execution_function', allowed_values=['None', 'cdf', 'linear'])
    validate_int('GLOSA_general', 'steps', min_value=1)
    validate_float('GLOSA_general', 'min_speed', min_value=0.0)
    validate_float('GLOSA_general', 'max_speed', min_value=0.0)
    validate_float('GLOSA_general', 'max_deceleration', min_value=0.0)
    validate_float('GLOSA_general', 'max_acceleration', min_value=0.0)

    # Validate [Multi_Agent] section
    validate_float('Multi_Agent', 'min_penetration_rate', min_value=0.0, max_value=1.0)
    validate_float('Multi_Agent', 'max_penetration_rate', min_value=0.0, max_value=1.0)
    validate_int('Multi_Agent', 'update_frequency', min_value=1)

    # Validate [Classic-Configs] section
    validate_str('Classic-Configs', 'algo_queue', allowed_values=['BASIC', 'WAITING'])
    validate_str('Classic-Configs', 'algo_multi', allowed_values=['SINGLE', 'MULTI'])
    validate_int('Classic-Configs', 'delay')
    validate_int('Classic-Configs', 'activation_distance')
    validate_bool('Classic-Configs', 'up_phase_index_observation')
    validate_bool('Classic-Configs', 'pre_phase_index_observation')

    # Validate [RL-Training] section
    validate_int('RL-Training', 'seed')
    validate_int('RL-Training', 'num_steps', min_value=1)
    validate_int('RL-Training', 'num_envs', min_value=1)
    validate_str('RL-Training', 'rl_agent', allowed_values=['SAC', 'PPO', 'TD3'])
    validate_str('RL-Training', 'action_type', allowed_values=['speed', 'acceleration'])

    # Validate [RL-Observation] section
    validate_int('RL-Observation', 'depth', min_value=1)
    validate_bool('RL-Observation', 'distance')
    validate_bool('RL-Observation', 'phase_arrival')
    validate_bool('RL-Observation', 'phase_arrival_maxspeed')
    validate_bool('RL-Observation', 'next_green_red_switch')
    validate_int('RL-Observation', 'num_switches', min_value=1)
    validate_bool('RL-Observation', 'cars_on_lane')
    validate_bool('RL-Observation', 'speed')
    validate_bool('RL-Observation', 'leader_distance')
    validate_bool('RL-Observation', 'leader_speed')
    validate_bool('RL-Observation', 'DTSE')

    # Validate [RL-Reward] section
    validate_bool('Reward', 'waiting')
    validate_float('Reward', 'waiting_factor')
    validate_bool('Reward', 'keep_speed')
    validate_float('Reward', 'keep_speed_factor')
    validate_bool('Reward', 'consumption')
    validate_float('Reward', 'consumption_factor')
    validate_bool('Reward', 'traveltime')
    validate_float('Reward', 'traveltime_factor')
    validate_bool('Reward', 'keep_action')
    validate_float('Reward', 'keep_action_factor')
    validate_bool('Reward', 'acceleration')
    validate_float('Reward', 'acceleration_factor')
    validate_float('Reward', 'reward_scaling_factor')
    validate_bool('Reward', 'step_punishment')
    validate_float('Reward', 'step_punishment_factor')

    # Validate [RL_Network] section
    validate_list_of_int('RL_Network', 'dtse_layers')
    validate_int('RL_Network', 'dtse_output_dim')
    validate_list_of_int('RL_Network', 'extractor_layers')
    validate_int('RL_Network', 'features_dim')
    validate_list_of_int('RL_Network', 'network_size')

    # Validate [wandb] section
    validate_str('wandb', 'project')
    validate_str('wandb', 'mode', allowed_values=['online', 'disabled'])



