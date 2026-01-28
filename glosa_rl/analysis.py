import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict
import os
import pickle
import plotly.graph_objects as go
import pandas as pd

def compare_seeded_trainings(log_dirs: Dict[str, List[str]]):
    """
    This function creates a training plot of a config with different seeds and also enables to compare it to other configs.
    :param log_dirs: dictionary with the log directories of the different training runs. The keys are the names of the
    different training runs and the values are lists of the log directories of the different seeds.
    """
    plt.figure(figsize=(10, 6))

    for config_name, directories in log_dirs.items():
        all_rewards = []

        for log_dir in directories:
            # Load the episodic rewards from the npy file
            rewards_path = os.path.join(log_dir, 'episode_rewards.npy')
            if os.path.exists(rewards_path):
                rewards = np.load(rewards_path)
                all_rewards.append(rewards)
            else:
                print(f"Warning: {rewards_path} not found.")
        
        # Cut the rewards to the length of the shortest run
        min_length = min([len(rewards) for rewards in all_rewards])
        all_rewards = [rewards[:min_length] for rewards in all_rewards]

        # Compute the mean and standard deviation of the rewards across seeds
        if all_rewards:
            all_rewards = np.array(all_rewards)
            mean_rewards = np.mean(all_rewards, axis=0)
            std_rewards = np.std(all_rewards, axis=0)

            # Plot the mean rewards with a shaded area for the standard deviation
            episodes = np.arange(len(mean_rewards))
            plt.plot(episodes, mean_rewards, label=f'{config_name} (mean)')
            plt.fill_between(episodes, mean_rewards - std_rewards, mean_rewards + std_rewards, alpha=0.2)

    plt.xlabel('Episode')
    plt.ylabel('Episodic Reward')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join('content', 'comparative_training.png'))

    # Example usage:
        # log_dirs = {
        #     'config_1': ['path/to/run1', 'path/to/run2', 'path/to/run3', 'path/to/run4']
        # }

        # compare_seeded_trainings(log_dirs)

def compare_trajectories(log_dirs: Dict[str, str]):
    """
    This function creates a plot of the trajectories of different training runs.
    :param log_dirs: dictionary with the log directories of the different training runs. The keys are the names of the
    different training runs and the values are the log directories of the different training runs.
    """
    plt.figure(figsize=(10, 6))

    # first load the pickle data
    data_dict = {}
    for config_name, log_dir in log_dirs.items():
        # Load the trajectories from the pickle file
        data_path = os.path.join(log_dir, 'tl_info.pkl')
        if os.path.exists(data_path):
            with open(data_path, 'rb') as f:
                data_dict[config_name] = pickle.load(f)
        else:
            print(f"Warning: {data_path} not found.")
            continue
    
    # check that the 'tls' content is the same for all configs
    tls = data_dict[list(data_dict.keys())[0]]['tls']
    for config_name, data in data_dict.items():
        if data['tls'] != tls:
            raise ValueError(f"Traffic light states are not the same for all configs.")
    
    # Plot the trajectories together with the traffic light states
    layout = go.Layout(
            xaxis=dict(title='time(s)'),
            yaxis=dict(title='distance(m)')
        )
    fig = go.Figure(layout=layout)
    
    color_map = {'r': 'red', 'Y': 'yellow', 'G': 'green', 'g': 'green'}
    
    for tl in tls:
        phases = tls[tl]['phases']
        distances = tls[tl]['distance']
        xs = np.linspace(1, len(phases), len(phases))
        df = pd.DataFrame({'x': xs, 'y': distances, 'color': phases})

        for phase, color in color_map.items():
            fig.add_scattergl(
                x=xs, 
                y=df.y.where(df.color == phase), 
                line={'color': color, 'width': 3}, 
                showlegend=False
            )
    
    for config_name, data in data_dict.items():
        data = data['ego_trajectory']
        start_time = min(data.keys())
        distance_values = [value['distance'] for value in data.values()]
        fig.add_scatter(
                    x=[i - start_time for i in data.keys()],
                    y=distance_values,
                    mode='lines',
                    name=config_name,
                    line={'width': 1},
                )
    
    # save the fig
    fig.write_html(os.path.join('content', 'comparative_trajectories.html'))

    # Example usage:
        # log_dirs = {
        #     'config_1': 'path/to/run1',
        #     'config_2': 'path/to/run2'
        # }

        # compare_trajectories(log_dirs)

def compare_observator_statistics(log_dirs: Dict[str, str], statistics: str, plot_sum: bool = False):
    """
    This function creates a plot of the statistics of the observator of different training runs.
    :param log_dirs: dictionary with the log directories of the different training runs. The keys are the names of the
    different training runs and the values are the log directories of the different training runs.
    :param statistics: the statistics that should be compared
    :param plot_sum: whether the sum of the values till the current timestep should be plotted
    """
    assert statistics in ['speed', 'action', 'distance', 'fuel', 'acceleration', 'co2', 'energy'], "Unknown statistics" 

    plt.figure(figsize=(10, 6))
    for config_name, log_dir in log_dirs.items():
        # Load the npy file
        data_path = os.path.join(log_dir, f'{statistics}.npy')
        if os.path.exists(data_path):
            data = np.load(data_path)
        else:
            print(f"Warning: {data_path} not found.")
            continue
        if plot_sum:
            data = np.cumsum(data)
        plt.plot(data, label=config_name)
        plt.y_label = statistics
        plt.legend()
        plt.savefig(os.path.join('content', f'comparative_{statistics}.png'))
        plt.close()

    # Example usage:
    #     log_dirs = {
    #     'test': 'path/to/run/eval_1/500'
    # }

    # compare_observator_statistics(log_dirs, 'co2')
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--log_dirs', nargs='+', required=True, help='Paths to log directories')
    parser.add_argument('--names', nargs='+', required=True, help='Names for each log directory')
    args = parser.parse_args()
    log_dirs = dict(zip(args.names, args.log_dirs))
    compare_trajectories(log_dirs)