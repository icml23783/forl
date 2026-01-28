"""
This script iterates over all forl results and finds the runs with the same 
group name. The results of those runs are then aggregated into mean and std
values, which can be used in academic papers.
"""

import os
import argparse
import json
import numpy as np


def safe_load_json(path: str):
    """Load a JSON file safely."""
    try:
        with open(path, 'r') as f:
            return json.load(f)
    except Exception as e:
        print(f"[WARN] Failed to load JSON: {path} ({e})")
        return None


def parse_runs(group_name: str, base_path: str):
    """Find all runs belonging to a given group name."""
    runs = []
    for root, _, files in os.walk(base_path):
        if 'config.json' in files:
            config = safe_load_json(os.path.join(root, 'config.json'))
            if config and config.get('group_name') == group_name:
                runs.append(root)
    return runs


def get_all_groupnames(base_path: str):
    """Collect all unique group names in a results folder."""
    group_names = []
    for dir in os.listdir(base_path):
        if dir == "groupname_results":
            continue
        config_path = os.path.join(base_path, dir, 'config.json')
        if os.path.exists(config_path):
            config = safe_load_json(config_path)
            if config:
                group_name = config.get('group_name')
                if group_name and group_name not in group_names:
                    group_names.append(group_name)
    return group_names


def create_seed_results(group_name: str, target_dir: str, base_path: str,
                        add_supervised_results: bool, add_analysis_results: bool, add_wmu_results: bool):
    """
    Aggregate results for a group across seeds and save mean/std.
    Prints warnings if NaN values are encountered.
    """
    os.makedirs(os.path.join(target_dir, group_name), exist_ok=True)
    runs = parse_runs(group_name, base_path)

    mean_rewards, mean_sum_forecasting_differences = [], []
    forecasting_results = None
    lipschitz_results_001, lipschitz_results_01, lipschitz_results_1 = [], [], []
    compression_results = []

    # prepare supervised results dict (if any)
    supervised_runs_results = None
    if add_supervised_results and runs:
        supervised_path = os.path.join(runs[0], 'sap')
        if os.path.exists(supervised_path):
            supervised_runs_results = {k: [] for k in os.listdir(supervised_path)}
    
    # prepare wmu results dict (if any)
    wmu_runs_results = None
    if add_wmu_results and runs:
        wmu_path = os.path.join(runs[0], 'wmu')
        if os.path.exists(wmu_path):
            wmu_runs_results = {k: {'test_loss': [], '1': [], '4': [], '9': []} for k in os.listdir(wmu_path)}

    for run in runs:
        test_path = os.path.join(run, 'test_results.json')
        terl = False
        if not os.path.exists(test_path):
            test_path = os.path.join(run, 'test_results_terl.json')
            terl = True
        if os.path.exists(test_path):
            results = safe_load_json(test_path)
            if results:
                # reward
                if "avg_env_reward" in results:
                    r = results.get("avg_env_reward")
                else:
                    r = results.get("avg_reward")
                if r is None or np.isnan(r):
                    print(f"[NaN WARNING] avg_reward is {r} in {test_path}")
                mean_rewards.append(r)

                # complete forecasting
                if not terl:
                    cf = results.get('avg_sum_forecasting_differences')
                    if cf is None or np.isnan(cf):
                        print(f"[NaN WARNING] avg_sum_forecasting_differences is {cf} in {test_path}")
                    mean_sum_forecasting_differences.append(cf)

        # supervised results
        if add_supervised_results and supervised_runs_results is not None:
            for supervised_run in supervised_runs_results.keys():
                sup_path = os.path.join(run, 'sap', supervised_run, 'results.json')
                if os.path.exists(sup_path):
                    sup_results = safe_load_json(sup_path)
                    if sup_results:
                        sum_of_errors = sup_results.get("sum_of_errors")
                        if sum_of_errors is None or np.isnan(sum_of_errors):
                            print(f"[NaN WARNING] supervised[{supervised_run}] is {sum_of_errors} in {sup_path}")
                        supervised_runs_results[supervised_run].append(sum_of_errors)
        
        # wmu results
        if add_wmu_results and wmu_runs_results is not None:
            for wmu_run in wmu_runs_results.keys():
                wmu_path = os.path.join(run, 'wmu', wmu_run, 'test_result.json')
                if os.path.exists(wmu_path):
                    wmu_results = safe_load_json(wmu_path)
                    if wmu_results:
                        acc = wmu_results.get('test_loss')
                        if acc is None or np.isnan(acc):
                            print(f"[NaN WARNING] wmu[{wmu_run}] is {acc} in {wmu_path}")
                        wmu_runs_results[wmu_run]['test_loss'].append(wmu_results.get('test_loss'))
                        wmu_runs_results[wmu_run]['1'].append(wmu_results.get("horizon_results")['1'].get('avg_complete_forecasting_result'))
                        wmu_runs_results[wmu_run]['4'].append(wmu_results.get("horizon_results")['4'].get('avg_complete_forecasting_result'))
                        wmu_runs_results[wmu_run]['9'].append(wmu_results.get("horizon_results")['9'].get('avg_complete_forecasting_result'))

        # analysis results
        if add_analysis_results:
            ana_path = os.path.join(run, 'lipschitz_analysis_continuous', 'metrics.json')
            if os.path.exists(ana_path):
                analysis = safe_load_json(ana_path)
                if analysis:
                    for eps, arr, key in zip(
                        ['0.001', '0.01', '0.1'],
                        [lipschitz_results_001, lipschitz_results_01, lipschitz_results_1],
                        ['mean_Q']*3
                    ):
                        val = analysis['summary'][eps][key]
                        if val is None or np.isnan(val):
                            print(f"[NaN WARNING] lipschitz {eps} is {val} in {ana_path}")
                        arr.append(val)

                    comp = analysis.get('compression_analysis')
                    if comp is None or np.isnan(comp):
                        print(f"[NaN WARNING] compression_analysis is {comp} in {ana_path}")
                    compression_results.append(comp)

    # --- aggregate
    def mean_std(arr):
        return (float(np.mean(arr)), float(np.std(arr))) if arr else (None, None)

    mean_reward, std_reward = mean_std(mean_rewards)
    mean_sum_forecasting_differences, std_sum_forecasting_differences = mean_std(mean_sum_forecasting_differences)

    forecasting_result = std_forecasting_result = None
    if forecasting_results:
        forecasting_result = {k: float(np.mean(v)) for k, v in forecasting_results.items()}
        std_forecasting_result = {k: float(np.std(v)) for k, v in forecasting_results.items()}

    mean_supervised_results = std_supervised_results = None
    if add_supervised_results and supervised_runs_results is not None:
        mean_supervised_results = {k: float(np.mean(v)) for k, v in supervised_runs_results.items()}
        std_supervised_results = {k: float(np.std(v)) for k, v in supervised_runs_results.items()}
    
    mean_wmu_testloss_results = std_wmu_testloss_results = None
    mean_wmu_1_results = std_wmu_1_results = None
    mean_wmu_4_results = std_wmu_4_results = None
    mean_wmu_9_results = std_wmu_9_results = None
    if add_wmu_results and wmu_runs_results is not None:
        mean_wmu_testloss_results = {k: float(np.mean(v['test_loss'])) for k, v in wmu_runs_results.items()}
        std_wmu_testloss_results = {k: float(np.std(v['test_loss'])) for k, v in wmu_runs_results.items()}
        mean_wmu_1_results = {k: float(np.mean(v['1'])) for k, v in wmu_runs_results.items()}
        std_wmu_1_results = {k: float(np.std(v['1'])) for k, v in wmu_runs_results.items()}
        mean_wmu_4_results = {k: float(np.mean(v['4'])) for k, v in wmu_runs_results.items()}
        std_wmu_4_results = {k: float(np.std(v['4'])) for k, v in wmu_runs_results.items()}
        mean_wmu_9_results = {k: float(np.mean(v['9'])) for k, v in wmu_runs_results.items()}
        std_wmu_9_results = {k: float(np.std(v['9'])) for k, v in wmu_runs_results.items()}

    mean_lipschitz_001, std_lipschitz_001 = mean_std(lipschitz_results_001)
    mean_lipschitz_01, std_lipschitz_01 = mean_std(lipschitz_results_01)
    mean_lipschitz_1, std_lipschitz_1 = mean_std(lipschitz_results_1)
    mean_compression, std_compression = mean_std(compression_results)

    results = {
        'runs': runs,
        'mean_rewards': mean_reward,
        'std_rewards': std_reward,
        'mean_sum_forecasting_differences': mean_sum_forecasting_differences,
        'std_sum_forecasting_differences': std_sum_forecasting_differences,
        'forecasting_results': forecasting_result,
        'std_forecasting_results': std_forecasting_result,
        'mean_supervised_results': mean_supervised_results,
        'std_supervised_results': std_supervised_results,
        'mean_wmu_testloss_results': mean_wmu_testloss_results,
        'std_wmu_testloss_results': std_wmu_testloss_results,
        'mean_wmu_1_results': mean_wmu_1_results,
        'std_wmu_1_results': std_wmu_1_results,
        'mean_wmu_4_results': mean_wmu_4_results,
        'std_wmu_4_results': std_wmu_4_results,
        'mean_wmu_9_results': mean_wmu_9_results,
        'std_wmu_9_results': std_wmu_9_results,
        'mean_lipschitz_001': mean_lipschitz_001,
        'std_lipschitz_001': std_lipschitz_001,
        'mean_lipschitz_01': mean_lipschitz_01,
        'std_lipschitz_01': std_lipschitz_01,
        'mean_lipschitz_1': mean_lipschitz_1,
        'std_lipschitz_1': std_lipschitz_1,
        'mean_compression': mean_compression,
        'std_compression': std_compression
    }

    out_path = os.path.join(target_dir, group_name, 'seed_results.json')
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=4)
    print(f"[INFO] Saved aggregated results for {group_name} to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_path", type=str, required=False,
                        default="forl/training/highway-fast-v0/HPC_results",
                        help="Path to the folder with experiment results")
    parser.add_argument("--add_supervised_results", action="store_true", default=True,
                        help="Include sap results if available")
    parser.add_argument("--add_wmu_results", action="store_true", default=True,
                        help="Include wmu results if available")
    parser.add_argument("--add_analysis_results", action="store_true", default=True,
                        help="Include lipschitz/compression results if available")
    args = parser.parse_args()

    group_names = get_all_groupnames(args.base_path)

    results_dir = os.path.join(args.base_path, "groupname_results")
    os.makedirs(results_dir, exist_ok=True)

    for group_name in group_names:
        print(f"\n[INFO] Processing group: {group_name}")
        create_seed_results(
            group_name,
            results_dir,
            args.base_path,
            add_supervised_results=args.add_supervised_results,
            add_wmu_results=args.add_wmu_results,
            add_analysis_results=args.add_analysis_results
        )
