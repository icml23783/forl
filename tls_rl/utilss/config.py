from stable_baselines3 import A2C, PPO, SAC


# define the algorithm classes currently supported
algorithm_classes = {
    "PPO": PPO,
    "SAC": SAC,
    "A2C": A2C
}