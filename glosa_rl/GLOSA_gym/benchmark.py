import shutil
import os
import logging
import numpy as np
import configparser
from GLOSA_gym.environment import DecentralizedGlosaEnv, CentralizedGlosaEnv
from agents.glosa_agent_factory import AgentFactory
from tqdm import tqdm

def run_benchmark(
    config: configparser.ConfigParser,
    sumo_path: str,
    experiment_name: str,
    agent_type: str,
    num_episodes: int = 10
) -> dict:
    """
    Run benchmark scenarios for GLOSA environment evaluation.

    Executes a series of benchmark episodes using the specified agent type in the GLOSA environment,
    and computes average per-step rewards and individual reward components.

    Args:
        config (configparser.ConfigParser): Configuration object for the environment.
        sumo_path (str): Path to SUMO configuration files.
        experiment_name (str): Name of the current experiment.
        agent_type (str): Type of agent to use for the benchmark (e.g., 'normal', 'classic', etc.).
        num_episodes (int, optional): Number of episodes to run for the benchmark. Defaults to 10.

    Returns:
        dict: Dictionary of average individual rewards per step, grouped by reward category.
    """
    # Initialize environment and agent
    env = DecentralizedGlosaEnv(config, sumo_path, experiment_name, add_ego=True, env_num=0)
    agent = AgentFactory(agent_type).create()

    # Initialize tracking variables
    total_reward = 0
    individual_rewards = {}
    total_steps = 0

    # Generate benchmark episodes
    min_start_time = config.getint('Simulation', 'min_start_time')
    max_start_time = config.getint('Simulation', 'max_start_time')
    benchmark_episodes = np.random.randint(min_start_time, max_start_time, size=num_episodes)

    # Run benchmark episodes
    for episode, start_time in tqdm(enumerate(benchmark_episodes), total=num_episodes, desc="Running benchmark episodes"):
        state, _ = env.reset(begin_time=start_time)
        episode_reward, done = 0, False

        while not done:
            action, _ = agent.predict(state)
            result = env.step(action)
            state, reward, done, truncation, info = result
            total_steps += 1
            episode_reward += reward

            # Accumulate individual rewards
            for key, value in info['individual_rewards'].items():
                if key not in individual_rewards:
                    individual_rewards[key] = []
                individual_rewards[key].append(value)

        total_reward += episode_reward

    # Calculate average rewards
    mean_step_individual_rewards = {}
    for reward_category, reward_list in individual_rewards.items():
        reward_keys = list(reward_list[0].keys())
        mean_step_individual_rewards[reward_category] = {key: np.mean([reward[key] for reward in reward_list]).item() for key in reward_keys}
    
    print(mean_step_individual_rewards)

    return mean_step_individual_rewards

if __name__ == "__main__":
    print("Can not execute as main module")
    exit()
else:
    log = logging.getLogger("__main__." + __name__)