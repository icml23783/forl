# Forecasting-Conditioned Reinforcement Learning (FoRL)

This repository contains the code for **FoRL: Embedding Multi-Step Self-Forecasting as an Inductive Bias in
Reinforcement Learning** (under review at ICML 2026).

FoRL extends model-free RL agents by augmenting the policy with multi-step self-forecasts. The policy jointly predicts its next action and a sequence of future actions, and conditions its own learning on these forecasts via two mechanisms:

- **Reward Conditioning (RC):** Adds a shaping reward that penalizes deviations between forecasted and executed actions.
- **Loss Conditioning (LC):** Adds an auxiliary forecasting loss to the PPO training objective.

Across discrete (LunarLander-v3, Traffic Signal Control) and continuous (Highway-env) benchmarks with forecast horizons L in {2, 5, 10}, FoRL consistently improves forecastability while maintaining competitive environment returns. A case study on Traffic Signal Control demonstrates how FoRL's internal forecasts enable vehicle-side Green Light Optimized Speed Advisory (GLOSA).

## Repository Structure

```
TLSxGLOSA/
├── forecasting_rl/     # Main code for the paper (see below)
├── tls_rl/             # Traffic Light Signal RL environment support
├── glosa_rl/           # GLOSA downstream application task support
└── environment.yaml    # Conda environment
```

### `forecasting_rl/` -- Main Paper Code

All core algorithms, baselines, evaluation modules, and analysis scripts live here. See the detailed breakdown below.

### `tls_rl/` -- Traffic Signal Control Environment

Support package for running the SUMO-based Traffic Signal Control environment used in the paper. Provides the simulation setup, network definitions, and environment interface needed by `forecasting_rl`.

### `glosa_rl/` -- GLOSA Downstream Application

Support package for the Green Light Optimized Speed Advisory (GLOSA) downstream application task. Used to evaluate whether FoRL's forecasts can enable practical vehicle-side speed advisory.

## Setup

```bash
conda env create -f environment.yaml
conda activate forl
```


## `forecasting_rl/` Structure

```
forecasting_rl/
├── forl/               # Core FoRL implementation (RC + LC)
├── exforl/             # External FoRL ablation variant
├── base/               # Baseline PPO training
├── terl/               # TERL baseline (You et al., 2025)
├── action_chunking/    # Open-loop action chunking baseline
├── action_prolonging/  # Action prolonging baseline
├── sap/                # Supervised Action Prediction evaluation
├── wmu/                # World-Model Unrolling evaluation
├── analysis/           # Analysis and plotting scripts
├── common/             # Shared utilities
└── slurm/              # SLURM job scripts
```

### Core Modules

#### `forl/` -- FoRL Agents

The main contribution. Trains PPO agents with an expanded action head that outputs both the current action and L-1 future action forecasts (Eq. 4). Supports both Reward Conditioning (Eq. 8) and Loss Conditioning (Eq. 9).

| File | Description |
|------|-------------|
| `train.py` | Training entry point for FoRL agents |
| `test.py` | Evaluation and metric computation |
| `model_factory.py` | Constructs FoRL policy networks with expanded output heads |
| `ppo_with_forecastloss.py` | Custom PPO that adds the auxiliary forecasting loss (LC) |
| `evaluation.py` | Evaluation utilities (IF, SAP, WMU metrics) |
| `wrappers.py` | Environment wrappers for observation augmentation (Eq. 7) and reward shaping (Eq. 8) |
| `utils.py` | FoRL-specific helpers |
| `config.yaml` | Hyperparameters per environment (kappa, lambda, L, etc.) |

Key config parameters:
- `forecast_horizon`: Number of steps to forecast (L)
- `forecasting_penalty`: RC weight (kappa, negative values penalize mismatch)
- `forecasting_loss_weight`: LC weight (lambda)
- `forecasting_penalty_decay`: Geometric decay factor (beta)
- `add_predictions_to_state`: Whether to augment observations with prior forecasts

#### `exforl/` -- External FoRL (Section 4.3 ablation)

An ablation variant where forecasting is handled by a separate parallel network rather than being integrated into the policy. This isolates the effect of tightly coupling action prediction and multi-step forecasting within a single network.

#### `base/` -- Baseline PPO

Standard PPO training without forecasting objectives. Serves as the baseline for all comparisons (Table 1). Uses Stable-Baselines3 with MLP policies (256-256).

#### `terl/` -- TERL Baseline (You et al., 2025)

Implementation of Trajectory Entropy RL, which adds a simplicity regularizer via a predictability reward weighted by alpha. Used as a comparative baseline (Section 4.1, Figure 1 row 3).

#### `action_chunking/` -- Action Chunking Baseline

Open-loop action commitment inspired by Li et al. (2025). Predicts and commits to L actions without incorporating new observations. Used to demonstrate the advantage of FoRL's closed-loop approach (Section 4.3, Table 4a).

#### `action_prolonging/` -- Action Prolonging Baseline

Action repetition approach similar to TempoRL (Biedenkapp et al., 2021), where the agent learns how long to repeat the current action.

### Evaluation Modules

#### `sap/` -- Supervised Action Prediction (Section 2, Eq. 2-3)

Post-hoc forecasting evaluation. Trains a Transformer-based predictor on recorded trajectories to forecast future action sequences. Includes the inner-state variant (SAP_IS) that uses hidden activations from the policy network (Chung et al., 2024).

| File | Description |
|------|-------------|
| `train.py` | Train SAP/SAP_IS predictors |
| `test.py` | Evaluate forecasting accuracy |
| `models.py` | Transformer-based predictor architecture |

#### `wmu/` -- World-Model Unrolling (Section 3)

Learns a Transformer dynamics model from recorded trajectories and unrolls the frozen policy in imagination to obtain action forecasts.

| File | Description |
|------|-------------|
| `train_worldmodel.py` | Train the Transformer dynamics model |
| `worldmodel_forecasting.py` | Unroll policy in imagination for forecasting |
| `models.py` | Transformer world model architecture |

### Analysis

#### `analysis/` -- Figures and Metrics (Section 4.2)

Scripts for reproducing the paper's analysis:

| File | Description |
|------|-------------|
| `lipschitz.py` / `lipschitz_continuous.py` | Lipschitz proxy computation (Figure 2, Section 4.2) |
| `compression.py` | Codec-based compression factor (Figure 2) |
| `lipschitz_compression_barplots.py` | Combined bar plots |
| `action_dist_plot.py` / `action_dist_plot_continuous.py` | Action landscape visualization (Figure 3) |
| `state_preference.py` | State visitation analysis (Table 2) |
| `forecast_probabilities.py` | Forecast probability analysis (Figure 4b) |
| `information_gain_hidden.py` | Information gain of hidden layers for SAP_IS (Figure 8) |
| `gt_trajectory.py` | Ground truth trajectory visualization |
| `visitation_heatmap.py` | State visitation heatmaps |
| `create_pareto_plot.py` / `create_seed_results.py` | Pareto frontier and seed aggregation |

## Environments

| Environment | Action Space | Observation Dim | Details |
|-------------|-------------|-----------------|---------|
| **LunarLander-v3** | Discrete (4) | 8 | Position, velocity, angle, leg contacts. 5M training steps. |
| **Traffic Signal Control** | Discrete (4 phases) | Phase + volume + cell occupancy | SUMO-based single intersection. 3s decision interval, 3600s episodes. 5M steps, 16 envs. |
| **Highway-fast-v0** | Discrete (5) or Continuous (accel + steering) | Vehicle feature tensor | Ego vehicle on highway. 40s episodes. 2.5M steps, 16 envs. Discrete actions: lane left/right, accelerate, brake, maintain. |

## Usage

### Train a FoRL agent (Reward Conditioning)

```bash
python forecasting_rl/forl/train.py --env LunarLander-v3
```

### Train baseline PPO

```bash
python forecasting_rl/base/train.py --env LunarLander-v3
```

### Evaluate with SAP

```bash
python forecasting_rl/sap/train.py   # Train predictor on recorded data
python forecasting_rl/sap/test.py    # Evaluate forecasting accuracy
```

### Train World Model and evaluate WMU

```bash
python forecasting_rl/wmu/train_worldmodel.py
python forecasting_rl/wmu/worldmodel_forecasting.py
```

## References

- **FoRL (this work):** Anonymous.
- **SAP / SAP_IS / WMU:** Chung, S., Niekum, S., & Krueger, D. (2024). *Predicting future actions of reinforcement learning agents.* NeurIPS 37, 50876-50897.
- **TERL:** You, B., Wang, C., & Liu, H. (2025). *Trajectory entropy reinforcement learning for predictable and robust control.* arXiv:2505.04193.
- **Q-Chunking:** Li, Q., Purushwalkam, S., Meier, F., & Gupta, A. (2025). *Reinforcement learning with action chunking.* NeurIPS.
- **TempoRL:** Biedenkapp, A., Rajan, R., Hutter, F., & Lindauer, M. (2021). *TempoRL: Learning when to act.* ICML, 914-924.
- **Stable-Baselines3:** Raffin, A. et al. (2021). *Stable-Baselines3: Reliable reinforcement learning implementations.* JMLR 22(268), 1-8.
- **GLOSA:** Schlamp, A.-L. et al. (2023). *User-centric green light optimized speed advisory with reinforcement learning.* IEEE ITSC, 3463-3468.
- **SUMO:** Lopez, P. A. et al. (2018). *Microscopic traffic simulation using SUMO.* IEEE ITSC, 2575-2582.
