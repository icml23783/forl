import numpy as np
import matplotlib.pyplot as plt
import os

# Increase global font size for all plot text for high visibility
plt.rcParams.update({
    'font.size': 18,
    'axes.titlesize': 22,
    'axes.labelsize': 20,
    'xtick.labelsize': 18,
    'ytick.labelsize': 18,
    'legend.fontsize': 18,
    'figure.titlesize': 24,
})

def load_npz(path):
    data = np.load(path, allow_pickle=True)
    return (
        np.asarray(data["episode_rewards"], dtype=float),
        np.asarray(data["episode_env_rewards"], dtype=float),
        np.asarray(data["episode_prediction_rewards"], dtype=float),
        np.asarray(data["episode_entropies"], dtype=float),
    )


def running_mean_std(values, window):
    means = np.zeros_like(values)
    stds = np.zeros_like(values)
    for i in range(len(values)):
        w = values[max(0, i - window + 1): i + 1]
        means[i] = np.mean(w)
        stds[i] = np.std(w)
    return means, stds


def plot_reward_and_entropy_figure(
    episode_rewards,
    episode_env_rewards,
    episode_prediction_rewards,
    episode_entropies,
    save_dir: str,
    running_window: int = 25,
    add_std: bool = False,
    add_prediction_rewards: bool = False,
    fig_width: float = 10,    # Changed default width
    fig_height: float = 7.5,  # Changed default height for new aspect ratio
):
    x = np.arange(len(episode_rewards))

    # Change ratio here (was figsize=(12, 6)): wider would be (12, 6), square (8, 8), taller (8, 10)
    fig, ax1 = plt.subplots(figsize=(fig_width, fig_height))

    ax1.set_xlabel("Episode", fontsize=20)
    ax1.set_ylabel("Reward", fontsize=20)

    # === Running means ===
    env_mean, env_std = running_mean_std(episode_env_rewards, running_window)
    pred_mean, pred_std = running_mean_std(episode_prediction_rewards, running_window)

    # # === Plot raw rewards (faint) ===
    # ax1.plot(x, episode_env_rewards, alpha=0.15, label="Env Reward")
    # ax1.plot(x, episode_prediction_rewards, alpha=0.15, label="Pred Reward")

    # === Plot running mean ===
    ax1.plot(x, env_mean, label=f"Env Reward (mean {running_window})")
    if add_prediction_rewards:
        ax1.plot(x, pred_mean, label=f"Pred Reward (mean {running_window})")

    # === STD shading ===
    if add_std:
        ax1.fill_between(x, env_mean - env_std, env_mean + env_std, alpha=0.12)
        if add_prediction_rewards:
            ax1.fill_between(x, pred_mean - pred_std, pred_mean + pred_std, alpha=0.12)

    # LEFT legend (we'll extend it with entropy later)
    ax1_legend_handles, ax1_legend_labels = ax1.get_legend_handles_labels()

    # === RIGHT AXIS: ENTROPY ===
    ax2 = ax1.twinx()
    ax2.set_ylabel("Entropy", fontsize=20)

    entropy_mean, entropy_std = running_mean_std(episode_entropies, running_window)

    # Entropy mean line
    entropy_line, = ax2.plot(
        x,
        entropy_mean,
        linestyle="--",
        label=f"Entropy (mean {running_window})",
        color="black",
    )

    # # Raw entropy faint
    # ax2.plot(x, episode_entropies, linestyle=":", alpha=0.15, color="black")

    # STD shading
    if add_std:
        ax2.fill_between(
            x,
            entropy_mean - entropy_std,
            entropy_mean + entropy_std,
            alpha=0.10,
            color="black",
        )

    # === Combine legends (rewards + entropy) on left axis ===
    handles = ax1_legend_handles + [entropy_line]
    labels = ax1_legend_labels + [entropy_line.get_label()]
    ax1.legend(handles, labels, loc="lower left", fontsize=18)
    # Limit the y-axis for the reward plot (ax1)
    ax1.set_ylim([-500, 300])
    ax2.set_ylim([0, 1.5])

    plt.title("Episode Reward & Entropy (Running Mean)", fontsize=24)

    # Explicitly set tick label size (survives some matplotlib backends)
    ax1.tick_params(axis='both', which='major', labelsize=18)
    ax2.tick_params(axis='both', which='major', labelsize=18)

    os.makedirs(save_dir, exist_ok=True)
    outfile = os.path.join(save_dir, "reward_and_entropy.png")

    fig.tight_layout()
    plt.savefig(outfile, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"✅ Saved plot to: {outfile}")


if __name__ == "__main__":
    import argparse

    def str2bool(v):
        if isinstance(v, bool):
            return v
        v = v.lower()
        if v in ("yes", "true", "t", "y", "1"):
            return True
        if v in ("no", "false", "f", "n", "0"):
            return False
        raise argparse.ArgumentTypeError("Boolean value expected for --add_std")

    parser = argparse.ArgumentParser()
    parser.add_argument("--path", type=str, required=False, default="forl/training/LunarLander-v3/PPO_h1_addpr_gamma0.99_seed0/logs/rewards.npz")
    parser.add_argument("--window", type=int, default=50)
    parser.add_argument("--add_std", type=str2bool, default=False)
    parser.add_argument("--add_prediction_rewards", type=str2bool, default=False)
    parser.add_argument("--fig_width", type=float, default=10, help="Figure width in inches")
    parser.add_argument("--fig_height", type=float, default=7.5, help="Figure height in inches (controls ratio)")
    args = parser.parse_args()

    rewards, env_rewards, pred_rewards, entropies = load_npz(args.path)

    print(f"Loaded {len(rewards)} episodes")
    print(f"add_std = {args.add_std}, window = {args.window}")
    print(f"Figure size: width={args.fig_width}, height={args.fig_height}")

    plot_reward_and_entropy_figure(
        rewards,
        env_rewards,
        pred_rewards,
        entropies,
        save_dir=os.path.dirname(args.path),
        running_window=args.window,
        add_std=args.add_std,
        add_prediction_rewards=args.add_prediction_rewards,
        fig_width=args.fig_width,
        fig_height=args.fig_height,
    )
