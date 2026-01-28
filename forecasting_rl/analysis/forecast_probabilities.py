"""
This script analyzes the accuracy of probabilistic forecasts produced by a model in reinforcement learning experiments.
It evaluates how forecast accuracy and the fraction of retained predictions vary as a function of the forecast horizon and probability thresholds.
The script aggregates episode data, computes per-step and full-sequence accuracy metrics, and generates plots showing accuracy and result rates across different probability cutoffs.
It also visualizes the distribution of forecast probabilities for each prediction step, helping to assess model calibration and confidence.
"""

import argparse
import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional

def forecast_probabilities(episode_information: dict, base_path: Optional[str] = None):
    """
    Analyze forecast accuracy as a function of horizon under different probability thresholds.
    Also plots probability histograms per forecast step.

    Expected episode_information structure:
      episode_information[episode_id]['individual_probs'][step] -> array-like of probs for forecast steps
      episode_information[episode_id]['forecasts'][step]       -> array-like of correctness flags (True/False or 1/0),
                                                                  may contain None for missing labels.

    Saves:
      - full_acc_results.png  (accuracy & result-rate vs. horizon, per prob threshold)
      - prob_histograms.png   (per-step probability histograms)

    Returns:
      {
        "acc_by_step": {min_prob: [acc_step0, acc_step1, ...]},
        "full_acc_results": {
            min_prob: {"horizon": [...], "acc": [...], "result_rate": [...]},
            ...
        },
        "num_forecasts": int
      }
    """
    # ---------- collect ----------
    all_probs = []
    all_forecasts = []

    for episode in episode_information:
        # defensive: skip episodes without required keys
        epi = episode_information[episode]
        if 'individual_probs' not in epi or 'forecasts' not in epi:
            continue
        for step in epi['forecasts']:
            all_probs.append(epi['individual_probs'][step])
            all_forecasts.append(epi['forecasts'][step])

    if len(all_probs) == 0:
        raise ValueError("No probability/forecast data found in episode_information.")

    # Convert to arrays; coerce forecasts: None -> np.nan, True/False -> 1.0/0.0
    all_probs = np.array(all_probs, dtype=float)  # shape (N, H)
    # forecasts may be ragged; convert each row to list of float with nan on None
    _fcast_rows = []
    max_len = max(len(list(x.values())) for x in all_forecasts)
    for row in all_forecasts:
        vals = list(row.values())
        # pad if needed (defensive) with None
        if len(vals) < max_len:
            vals = vals + [None] * (max_len - len(vals))
        _fcast_rows.append([np.nan if (v is None) else float(v) for v in vals])
    all_forecasts = np.array(_fcast_rows, dtype=float)  # shape (N, H), with nans

    assert all_probs.shape == all_forecasts.shape, \
        f"Shape mismatch: probs {all_probs.shape} vs forecasts {all_forecasts.shape}"

    num_forecasts = all_probs.shape[1]

    # Stack: (..., 2) -> [:, :, 0]=prob, [:, :, 1]=label(0/1 or nan)
    prob_forecast_matching = np.stack([all_probs, all_forecasts], axis=-1)

    # ---------- helpers ----------
    def filter_by_probs(probs_matching, min_prob=0.01):
        # probs_matching: shape (N, 2): [prob, label]
        mask = probs_matching[:, 0] >= float(min_prob)
        return probs_matching[mask]

    def get_acc(results, min_prob=0.01):
        """
        Per-step accuracy after filtering by probability and removing NaN labels.
        Returns: list of length num_forecasts (np.nan where no data).
        """
        accs = []
        for f in range(num_forecasts):
            current = results[:, f, :]  # shape (N, 2)
            # remove rows with NaN labels
            lbl = current[:, 1]
            not_nan = ~np.isnan(lbl)
            current = current[not_nan]
            # min-prob filter
            current = filter_by_probs(current, min_prob)
            if len(current) > 0:
                acc = np.nanmean(current[:, 1])  # labels are 0/1, mean = accuracy
            else:
                acc = np.nan
            accs.append(acc)
        return accs

    def get_full_acc(results, max_horizon=None, min_prob=0.01):
        """
        Accuracy that ALL forecasts up to horizon h are correct (for h = 0..H-1),
        after filtering samples that have: (a) non-NaN labels up to h, (b) prob >= min_prob up to h.
        Returns dict with lists 'horizon', 'acc', 'result_rate'.
        """
        H = results.shape[1]
        if max_horizon is None:
            max_horizon = H
        max_horizon = min(max_horizon, H)

        acc_results = {'horizon': [], 'acc': [], 'result_rate': []}
        for h in range(max_horizon):
            # slice up to h inclusive -> [:, :h+1, :]
            cur = results[:, :h+1, :]  # shape (N, h+1, 2)
            lbls = cur[:, :, 1]        # shape (N, h+1)
            probs = cur[:, :, 0]

            # rows with all labels present
            have_labels = ~np.isnan(lbls)
            row_ok_labels = np.all(have_labels, axis=1)
            cur_lbls = lbls[row_ok_labels]
            cur_probs = probs[row_ok_labels]

            original_len = cur_lbls.shape[0]
            if original_len == 0:
                acc_results['horizon'].append(h)
                acc_results['acc'].append(np.nan)
                acc_results['result_rate'].append(0.0)
                continue

            # min-prob filter across all steps up to h
            row_ok_probs = np.all(cur_probs >= float(min_prob), axis=1)
            cur_lbls = cur_lbls[row_ok_probs]

            if cur_lbls.shape[0] == 0:
                acc = np.nan
                rate = 0.0
            else:
                # all steps must be correct -> product == 1 or all True
                acc = np.mean(np.all(cur_lbls == 1.0, axis=1))
                rate = cur_lbls.shape[0] / float(original_len)

            acc_results['horizon'].append(h)
            acc_results['acc'].append(acc)
            acc_results['result_rate'].append(rate)

        return acc_results

    # ---------- compute stats ----------
    plt.rcParams["font.size"] = 20
    investigated_probs = [0, 0.8, 0.95]

    acc_by_step = {}
    for pthr in investigated_probs:
        acc_by_step[pthr] = get_acc(prob_forecast_matching, pthr)

    full_acc_results = {}
    for pthr in investigated_probs:
        full_acc_results[pthr] = get_full_acc(prob_forecast_matching, max_horizon=num_forecasts, min_prob=pthr)

    # ---------- plotting ----------
    if base_path is not None:
        os.makedirs(base_path, exist_ok=True)

        # 1) Accuracy & result-rate vs horizon
        fig, ax1 = plt.subplots(figsize=(8, 5))

        # accuracy curves
        for min_prob, stats in full_acc_results.items():
            ax1.plot(stats['horizon'], stats['acc'], marker='o', label=f"τ≥{min_prob}")
        ax1.set_xlabel("Horizon (k)")
        ax1.set_ylabel("Sequence accuracy")
        ax1.set_xticks(full_acc_results[investigated_probs[0]]['horizon'])
        ax1.grid(True)

        # shared legend under the plot
        ax1.legend(
            loc='lower left',
            bbox_to_anchor=(0.02, 0.02),
            frameon=False
        )

        # result rate on second axis
        ax2 = ax1.twinx()
        for min_prob, stats in full_acc_results.items():
            ax2.plot(stats['horizon'], stats['result_rate'], marker='s', linestyle="--", alpha=0.8)
        ax2.set_ylabel("Retention rate")

        ax1.grid(True, linestyle='--', alpha=0.6)
        ax2.grid(False)  # avoid double-grid if using twin axis

        # adapt the figsize
        fig.set_size_inches(10, 4)


        plt.tight_layout()
        if base_path is not None:
            plt.savefig(os.path.join(base_path, 'full_acc_results.png'), dpi=200)
        plt.close(fig)

        # 2) Probability histograms per forecast step
        # if many steps, keep a single row but wider figure
        cols = num_forecasts
        fig_w = max(4 * cols, 6)
        fig, axes = plt.subplots(1, cols, figsize=(fig_w, 4))
        if num_forecasts == 1:
            axes = [axes]
        for f in range(num_forecasts):
            ax = axes[f]
            ax.hist(all_probs[:, f], bins=20, edgecolor='black')
            ax.set_title(f"Prob Distribution for Step {f}")
            ax.set_xlabel("Probability")
            ax.set_ylabel("Frequency")
            ax.grid(True)

        plt.tight_layout()
        if base_path is not None:
            plt.savefig(os.path.join(base_path, 'prob_histograms.png'), dpi=200)
            print(f"Probability histograms saved to {os.path.join(base_path, 'prob_histograms.png')}")
        plt.close(fig)

    # ---------- return stats for further processing ----------
    return {
        "acc_by_step": acc_by_step,
        "full_acc_results": full_acc_results,
        "num_forecasts": num_forecasts
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", type=str, required=False, default="forl/training/tls/PPO_h5_pen-3.0_addpr_dc0.95_gamma0.99_glosaFalse_seed42",
                        help='Path to the training experiment directory.')
    args = parser.parse_args()

    # Load the episode information from the pickle file
    episode_info_path = os.path.join(args.run_dir, 'full_test_information.pkl')
    if not os.path.exists(episode_info_path):
        raise FileNotFoundError(f"Episode information file not found at {episode_info_path}")
    
    with open(episode_info_path, 'rb') as f:
        episode_information = pickle.load(f)
    
    # Run the analysis and save plots in the same directory
    results = forecast_probabilities(episode_information, base_path=args.run_dir)
    
    print(f"Analysis complete. Results saved to {args.run_dir}")
    print(f"Number of forecasts analyzed: {results['num_forecasts']}")
