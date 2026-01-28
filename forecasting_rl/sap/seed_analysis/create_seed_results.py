"""
This script iterates over all forl results and finds he run with the same 
group name. The results of those runs can then be used to generate the aggregated mean and std
needed for academic papers
"""

import os
import argparse
import json
import shutil
import numpy as np

def parse_runs(group_name: str, base_path: str = 'forl/training'):
    """
    Parses the runs for a given group name and returns the results.
    """
    runs = []
    for root, dirs, files in os.walk(base_path):
        for file in files:
            if file == 'config.json':
                with open(os.path.join(root, file), 'r') as f:
                    config = json.load(f)
                if 'group_name' not in config or config['group_name'] != group_name:
                    continue
                runs.append(root)
    return runs

def create_seed_results(group_name: str, target_dir: str="sap/seed_analysis/groupname_results"):
    # create folder for group_name
    os.makedirs(os.path.join(target_dir, group_name), exist_ok=True)
    # iterate over all runs
    runs = parse_runs(group_name)
    mean_rewards = []
    mean_complete_forecastings = []
    forecasting_results = None

    supervised_runs = os.listdir(os.path.join(runs[0], 'sap'))
    for supervised_run in supervised_runs:
        for run in runs:
            # open the results .json file
            assert os.path.exists(os.path.join(run, 'sap', supervised_run, 'test_results.json')), f"Test results file not found for run {run} and supervised run {supervised_run}"
            with open(os.path.join(run, 'test_results.json'), 'r') as f:
                results = json.load(f)
                mean_rewards.append(results['avg_reward'])
                mean_complete_forecastings.append(results['avg_complete_forecasting_result'])
                if forecasting_results is None:
                    forecasting_results = {k: [] for k in results['avg_forecasting_accuracies'].keys()}
                for k in results['avg_forecasting_accuracies'].keys():
                    forecasting_results[k].append(results['avg_forecasting_accuracies'][k])
    # generate mean and std of the results and save as json file
    mean_reward = np.mean(mean_rewards)
    std_reward = np.std(mean_rewards)
    mean_complete_forecasting = np.mean(mean_complete_forecastings)
    std_complete_forecasting = np.std(mean_complete_forecastings)
    forecasting_result = {k: np.mean(v) for k, v in forecasting_results.items()}
    std_forecasting_result = {k: np.std(v) for k, v in forecasting_results.items()}
    results = {
        'runs': runs,
        'mean_rewards': mean_reward,
        'std_rewards': std_reward,
        'mean_complete_forecasting': mean_complete_forecasting,
        'std_complete_forecasting': std_complete_forecasting,
        'forecasting_results': forecasting_result,
        'std_forecasting_results': std_forecasting_result
    }
    with open(os.path.join(target_dir, group_name, 'seed_results.json'), 'w') as f:
        json.dump(results, f, indent=4)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--group_name", type=str, default="PPO_h2_pen-0.1_w0_directaddpr_d0_dc0.95_0821")
    args = parser.parse_args()

    group_name = args.group_name

    create_seed_results(group_name)

