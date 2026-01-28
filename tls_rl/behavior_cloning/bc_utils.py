from torch.optim.lr_scheduler import _LRScheduler
import os
import shutil
import time
import math

from utilss.utils_ import add_scenario_configs, read_config_file


class WarmupCosineAnnealingLR(_LRScheduler):
    """
    A learning rate scheduler with a warmup phase followed by an optional cosine annealing phase.
    This is the same as the LearningRateSchedulerCallback in utils/callbacks.py, but it is a subclass of _LRScheduler.

    Args:
        optimizer (Optimizer): Wrapped optimizer.
        total_steps (int): Total number of training steps.
        warmup_steps (int): Steps for linearly increasing LR from 0 to initial_lr.
        initial_lr (float): The base (maximum) learning rate after warmup.
        cosine_annealing (bool): If True, applies cosine annealing after warmup.
        last_epoch (int): The index of last epoch. Default: -1.
    """
    def __init__(self, optimizer, total_steps, warmup_steps, initial_lr, cosine_annealing=True, last_epoch=-1):
        self.total_steps = total_steps
        self.warmup_steps = warmup_steps
        self.initial_lr = initial_lr
        self.cosine_annealing = cosine_annealing
        super(WarmupCosineAnnealingLR, self).__init__(optimizer, last_epoch)

    def get_lr(self):
        current_step = self.last_epoch + 1  # _LRScheduler uses last_epoch; current step is last_epoch + 1

        # Warmup phase: linearly increase LR from 0 to initial_lr
        if self.warmup_steps > 0 and current_step < self.warmup_steps:
            lr_factor = float(current_step) / float(max(1, self.warmup_steps))
        else:
            # Post-warmup phase
            if self.cosine_annealing and self.warmup_steps < self.total_steps:
                # Calculate progress through the post-warmup phase (from 0 to 1)
                progress = (current_step - self.warmup_steps) / float(self.total_steps - self.warmup_steps)
                lr_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
            else:
                lr_factor = 1.0

        # Update the learning rate for all parameter groups
        return [self.initial_lr * lr_factor for _ in self.optimizer.param_groups]


def setup_experiment_directory(dataset_path):
    # Create a unique experiment name with timestamp
    timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    experiment_name = f'bc_{dataset_path}_{timestamp}'

    # Set up experiment directory
    experiment_dir = os.path.join('behavior_cloning', 'training_runs', experiment_name)
    os.makedirs(experiment_dir, exist_ok=True)

    # Copy configuration files to experiment directory
    shutil.copy('behavior_cloning/behavior_cloning.ini', os.path.join(experiment_dir, 'behavior_cloning.ini'))
    shutil.copy(os.path.join('behavior_cloning', 'datasets', dataset_path, 'target_configs', 'train.ini'), os.path.join(experiment_dir, 'train.ini'))

    # Load GLOSA configuration
    target_config = read_config_file(os.path.join('behavior_cloning', 'datasets', dataset_path, 'target_configs', 'train.ini'))
    target_observation_type = target_config.get('RL-Training', 'observation_type')
    observation_type_config = read_config_file(os.path.join('behavior_cloning', 'datasets', dataset_path, 'target_configs', f'{target_observation_type}_configs.ini'))
    target_config._sections.update(observation_type_config._sections)
    target_config = add_scenario_configs(target_config)

    # also copy the observation type config
    shutil.copy(os.path.join('behavior_cloning', 'datasets', dataset_path, 'target_configs', f'{target_observation_type}_configs.ini'), os.path.join(experiment_dir, f'{target_observation_type}_configs.ini'))

    # copy the sumo files form the dataset to the experiment directory
    shutil.copytree(os.path.join('behavior_cloning', 'datasets', dataset_path, 'sumo'), os.path.join(experiment_dir, 'sumo'))
    sumo_path = os.path.join(experiment_dir, 'sumo')

    return experiment_name, experiment_dir, target_config, target_observation_type, sumo_path