"""
This script provides tools for analyzing the relationship between environment observations and model predictions
in reinforcement learning experiments. It aggregates episode data to evaluate forecast accuracy, computes
point-biserial correlations between each observation dimension and binary action predictions, and ranks features
by their correlation strength. The script is intended to help identify which aspects of the observation space
are most predictive of the agent's actions, and to provide insight into the interpretability and reliability
of the model's forecasts.
"""


import os
import argparse
import pickle
import numpy as np
from scipy.stats import pointbiserialr
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pointbiserialr
from typing import Optional

def false_forecasting_correlations(episode_information: dict):
    """
    Aggregate all episodes, then compute point-biserial correlations
    between each obs dimension and the binary predictions.
    """
    all_obs = []
    all_preds = []

    # Step 1: collect across episodes
    for data in episode_information.values():
        # obs: (T, obs_dim) → drop last row
        obs = np.array([o['base_observation'] for o in data['obs']])[:-1, :]
        # preds: (T, action_dim) → drop first, take dim-0, convert to int
        preds = np.array(data['actions'])[1:, 0].astype(int)

        if obs.shape[0] != preds.shape[0]:
            raise ValueError(f"Mismatch shapes: obs {obs.shape}, preds {preds.shape}")

        all_obs.append(obs)
        all_preds.append(preds)

    # concatenate
    all_obs = np.vstack(all_obs)        # shape (N, D)
    all_preds = np.concatenate(all_preds)  # shape (N,)

    N, D = all_obs.shape
    print(f"Total samples: {N}, feature dims: {D}")

    # Step 2: compute per-feature correlations
    corrs = []
    for i in range(D):
        x = all_obs[:, i]
        r, p = pointbiserialr(all_preds, x)
        corrs.append((i, r, p))
        print(f"Feature {i:2d}: r = {r:.3f}, p = {p:.3g}")

    # Step 3: rank features by |r|
    corrs_sorted = sorted(corrs, key=lambda tup: abs(tup[1]), reverse=True)
    print("\nTop features by absolute correlation:")
    for idx, r, p in corrs_sorted[:5]:
        print(f"  #{idx:2d}: |r|={abs(r):.3f} (r={r:.3f}, p={p:.3g})")

    return corrs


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
    import os
    import numpy as np
    import matplotlib.pyplot as plt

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
    investigated_probs = [0.01, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]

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
            ax1.plot(stats['horizon'], stats['acc'], marker='o', label=f"p≥{min_prob}")
        ax1.set_xlabel("Horizon")
        ax1.set_ylabel("Full Accuracy (all correct ≤ h)")
        ax1.set_xticks(full_acc_results[investigated_probs[0]]['horizon'])
        ax1.grid(True)

        # shared legend under the plot
        ax1.legend(
            loc='upper center',
            bbox_to_anchor=(0.5, -0.15),
            ncol=min(len(full_acc_results), 6),
            frameon=False
        )

        # result rate on second axis
        ax2 = ax1.twinx()
        for min_prob, stats in full_acc_results.items():
            ax2.plot(stats['horizon'], stats['result_rate'], marker='s', linestyle="--", alpha=0.8)
        ax2.set_ylabel("Result Rate (kept fraction)")

        plt.title("Full-Sequence Accuracy and Result Rate vs. Horizon")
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
        plt.close(fig)

    # ---------- return stats for further processing ----------
    return {
        "acc_by_step": acc_by_step,
        "full_acc_results": full_acc_results,
        "num_forecasts": num_forecasts
    }
        




if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", type=str, required=False, default=None,
                        help='Path to the training experiment directory.')
    args = parser.parse_args()

    forecast_probabilities(args.run_dir)
    false_forecasting_correlations(args.run_dir)
    