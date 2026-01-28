import logging
from typing import Tuple

from SUMO_gym.environment import SumoPhaseTlEnv

def run_benchmark(config, traffic_light, sumo_path, experiment_name, benchmark_starttimes=None) -> Tuple[float, dict]:
    env = SumoPhaseTlEnv(config, traffic_light, sumo_path, experiment_name, env_num=0)
    total_reward = 0
    individual_rewards = {}
    benchmark_episodes = config.getint('benchmark', 'num_episodes')
    if benchmark_starttimes is not None:
        if len(benchmark_starttimes) != benchmark_episodes:
            raise ValueError("Length of benchmark_starttimes must be equal to the number of benchmark episodes")
    else:
        benchmark_starttimes = [None] * benchmark_episodes

    for episode, start_time in enumerate(benchmark_starttimes):
        done = False
        env.reset(start_time=start_time, v2x_penetration=1 if start_time is not None else None, randomize_traffic=False)
        episode_reward = 0
        while not done:
            action = env.action_space.sample()
            obs, reward, done, _, info = env.step(action)
            current_individual_rewards = info['individual_rewards']
            for key, value in current_individual_rewards.items():
                if key not in individual_rewards:
                    individual_rewards[key] = 0
                individual_rewards[key] += value
            episode_reward += reward
        total_reward += episode_reward
        print(f'Episode reward: {episode_reward} for benchmark episode {episode}')
    benchmark_reward = total_reward / config.getint('benchmark', 'num_episodes')
    individual_rewards = {k: v / config.getint('benchmark', 'num_episodes') for k, v in individual_rewards.items()}
    step_benchmark_reward = (benchmark_reward / config.getint('simulation', 'episode_length')) * config.getint('simulation', 'green_duration')
    step_individual_rewards = {k: v / config.getint('simulation', 'episode_length') * config.getint('simulation', 'green_duration') for k, v in individual_rewards.items()}
    return step_benchmark_reward, step_individual_rewards

if __name__ == "__main__":
    print("Can not execute as main module")
    exit()
else:
    log = logging.getLogger("__main__." + __name__)