"""
This script analyzes and visualizes the information gain provided by hidden features in a neural network model.
It loads results from supervised forecasting experiments, extracts accuracy metrics for different network depths
(e.g., observation, hidden layers, action logits, action), and generates a line plot to illustrate how predictive
performance varies across these layers. The script is intended to help interpret the representational value of
hidden features in trained agents or models.
"""
import argparse
import os
import matplotlib.pyplot as plt
from typing import Dict
import json

def depth_to_label(depth: int, min_depth: int) -> str:
    """
    Map depth values to human-readable labels.
    min_depth = most negative depth (observation).
    """
    if depth == 0:
        return "action"
    elif depth == -1:
        return "action logits"
    elif depth == min_depth:
        return "observation"
    else:
        # hidden layers, counting from observation side
        hidden_index = abs(min_depth) - abs(depth)
        return f"hidden layer {hidden_index}"

def get_relevant_supervised_trainings(run_dir: str, architecture_type: str, seq_len: int, horizon: int) -> Dict[str, Dict[str, str]]:
    supervised_trainings = {}
    for dir in os.listdir(os.path.join(run_dir, "sap")):
        # opent he config file and check if the architecture type, seq_len and horizon are in the config and match the given values
        with open(os.path.join(run_dir, "sap", dir, "config.json"), "r") as f:
            config = json.load(f)
        if config["architecture_type"] == architecture_type and config["seq_len"] == seq_len and config["horizon"] == horizon:
            # open the result file and get the information gain of the hidden features
            results_path = os.path.join(run_dir, "sap", dir, "results.json")
            with open(results_path, "r") as f:
                results = json.load(f)
            if config["use_hidden_features"]:
                supervised_trainings[dir] = {'depth': config["hidden_features_depth"], 'result': results["full_acc"], "detailed_result": results["acc"]}
            else:
                supervised_trainings[dir] = {'depth': None, 'result': results["full_acc"], "detailed_result": results["acc"]}
    return supervised_trainings

def generate_plot(relevant_supervised_trainings: Dict[str, Dict[str, str]], run_dir: str):
    depths = [v['depth'] for v in relevant_supervised_trainings.values() if v['depth'] is not None]
    results = [v['result'] for v in relevant_supervised_trainings.values() if v['depth'] is not None]

    # value for depth None
    none_result = [v['result'] for v in relevant_supervised_trainings.values() if v['depth'] is None][0]

    # sort the depths and results by depth
    depths, results = zip(*sorted(zip(depths, results)))

    # plot
    plt.figure(figsize=(8, 5))
    plt.plot(depths, results, marker='o', linestyle='-', label="Total Accuracy")
    plt.axhline(y=none_result, color='r', linestyle='--', label=f"No Auxilery Information")

    # plot detailed results
    scatter_label_added = False
    for k, v in relevant_supervised_trainings.items():
        d = v["depth"]
        if d is not None:
            color = 'purple'
            detailed = v.get("detailed_result", {})
            n = len(detailed)
            for idx, (sub_k, sub_val) in enumerate(sorted(detailed.items(), key=lambda x: int(x[0]))):
                # decreasing alpha with index
                alpha = 1.0 - (idx / (n * 1.2))  # fades with depth index
                if not scatter_label_added:
                    plt.scatter(d, sub_val, color=color, alpha=alpha, s=50, zorder=3, label="Individual Accuracy")
                    scatter_label_added = True
                else:
                    plt.scatter(d, sub_val, color=color, alpha=alpha, s=50, zorder=3, label="_nolegend_")
    
    # set xticks with custom labels
    min_depth = min(depths)
    xtick_labels = [depth_to_label(d, min_depth) for d in depths]
    plt.xticks(depths, xtick_labels, rotation=30, ha="right")

    plt.xlabel("Auxilery Information")
    plt.ylabel("Accuracy")
    plt.title("Accuracy by Auxilery Information")
    plt.legend(loc="best")
    plt.xticks(depths, xtick_labels, rotation=15)
    plt.subplots_adjust(bottom=0.3)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.savefig(os.path.join(run_dir, "supervisedaccuracy_by_feature_depth.png"))
    plt.savefig(os.path.join(run_dir, "supervisedaccuracy_by_feature_depth.pdf"))
    print(f"Saved figure to {os.path.join(run_dir, 'supervisedaccuracy_by_feature_depth.png')}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", type=str, default=None, required=False)
    parser.add_argument("--architecture_type", type=str, default="MLP", required=False)
    parser.add_argument("--seq_len", type=int, default=1, required=False)
    parser.add_argument("--horizon", type=int, default=4, required=False)
    args = parser.parse_args()

    relevant_supervised_trainings = get_relevant_supervised_trainings(args.run_dir, args.architecture_type, args.seq_len, args.horizon)

    generate_plot(relevant_supervised_trainings, args.run_dir)