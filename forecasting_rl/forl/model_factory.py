import os
import gymnasium as gym
from stable_baselines3 import PPO, A2C

from forecasting_rl.forl.ppo_with_forecastloss import PPOwithForecastLoss, PolicyWithActionProbs

allowed_algorithms = {"PPO", "A2C"}


def linear_schedule(initial_value: float):
    """Linear learning rate schedule: decays from initial_value to 0."""
    def func(progress_remaining: float) -> float:
        return progress_remaining * initial_value
    return func


def parse_learning_rate(value):
    """Parse learning rate from config. Supports float or 'linear_<value>' string."""
    if isinstance(value, str) and value.startswith("linear_"):
        initial_lr = float(value.replace("linear_", ""))
        return linear_schedule(initial_lr)
    return float(value)


def create_model(
    algorithm: str,
    env,
    policy,
    policy_kwargs,
    log_dir,
    base_seed,
    forecast_loss_weight,
    forecast_horizon,
    gamma,
    pre_trained_agent,
    **kwargs,
):
    """
    Create an RL model with algo-specific hyperparameters loaded from YAML-style configs.

    Expects hyperparameters in kwargs under keys like 'all_configs/learning_rate', etc.
    """

    if algorithm not in allowed_algorithms:
        raise ValueError(f"Algorithm {algorithm} not supported")

    def cfg(key, default=None):
        """Helper: read 'all_configs/<key>' from kwargs."""
        return kwargs.get(f"all_configs/{key}", default)

    num_envs = cfg("num_envs", 1)

    # =========================
    # PPO
    # =========================
    if algorithm == "PPO":
        ppo_kwargs = dict(
            gamma=gamma,
            seed=base_seed,
            policy_kwargs=policy_kwargs,
            verbose=1,
            tensorboard_log=log_dir,
        )

        for key in [
            "learning_rate",
            "use_sde",
            "sde_sample_freq",
            "normalize_advantage",
            "ent_coef",
            "vf_coef",
            "clip_range",
            "max_grad_norm",
            "n_steps",
            "batch_size",
            "n_epochs",
        ]:
            val = cfg(key)
            if val is not None:
                if key == "learning_rate":
                    val = parse_learning_rate(val)
                ppo_kwargs[key] = val

        # Keep total batch size stable across num_envs (like rl-zoo)
        # if "n_steps" in ppo_kwargs and num_envs is not None and num_envs > 0:
        #     ppo_kwargs["n_steps"] = int(ppo_kwargs["n_steps"] // num_envs)

        # FoRL variant
        if forecast_loss_weight > 0:
            if pre_trained_agent is not None:
                return PPOwithForecastLoss.load(
                    os.path.join(pre_trained_agent, "final.zip"),
                    env=env,
                )
            else:
                return PPOwithForecastLoss(
                    PolicyWithActionProbs,
                    env,
                    forecast_loss_weight=forecast_loss_weight,
                    forecast_horizon=forecast_horizon,
                    continuous_action_space=isinstance(env.action_space, gym.spaces.Box),
                    **ppo_kwargs,
                )
        # Standard PPO
        else:
            if pre_trained_agent is not None:
                return PPO.load(
                    os.path.join(pre_trained_agent, "final.zip"),
                    env=env,
                )
            else:
                return PPO(
                    policy,
                    env,
                    **ppo_kwargs,
                )

    # =========================
    # A2C
    # =========================
    if algorithm == "A2C":
        a2c_kwargs = dict(
            verbose=1,
            seed=base_seed,
            gamma=gamma,
            policy_kwargs=policy_kwargs,
            tensorboard_log=log_dir,
        )

        for key in [
            "learning_rate",
            "n_steps",
            "ent_coef",
            "vf_coef",
            "max_grad_norm",
            "use_sde",
            "sde_sample_freq",
        ]:
            val = cfg(key)
            if val is not None:
                if key == "learning_rate":
                    val = parse_learning_rate(val)
                a2c_kwargs[key] = val

        return A2C(
            policy,
            env,
            **a2c_kwargs,
        )

