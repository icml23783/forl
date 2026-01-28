import os
import torch
import tqdm
import wandb
from torch.glosa_utils.data import DataLoader
import configparser
import time
import shutil
import math 
import sys
import logging
import ast
import argparse
from copy import deepcopy
from torch.optim.lr_scheduler import _LRScheduler
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from behavior_cloning.behavior_cloning_glosa_utils.dataset import BehaviorCloningDataset, split_dataset
from GLOSA_gym.helpers import add_scenario_configs
from GLOSA_gym.agent_utils import create_agent
from GLOSA_gym.environment import DecentralizedGlosaEnv, CentralizedGlosaEnv


def run_offline_training(wandb_online: bool = False):
    config = configparser.ConfigParser()
    config.read('behavior_cloning/behavior_cloning.ini')
    dataset_path = config.get('BehaviorCloning', 'dataset')
    base_path = os.path.join('behavior_cloning', 'training_runs')
    randomization_states = ast.literal_eval(config.get('BehaviorCloning', 'randomization_states'))
    
    # Call the function to set up the experiment directory and get the sumo path
    experiment_name, experiment_dir, glosa_config, observation_type, sumo_path = setup_experiment_directory(dataset_path)
    wandb_configs = prepare_wandb_configs(glosa_config)

    # Initialize wandb
    wandb.init(
        project="glosa_bc",
        name=experiment_name,
        mode="online" if wandb_online else "disabled",
        config={
            "dataset": dataset_path,
            "batch_size": config.getint('BehaviorCloning', 'batch_size'),
            "num_epochs": config.getint('BehaviorCloning', 'num_epochs'),
            "initial_lr": 5e-4,
            "warmup_steps": 10,
            "observation_type": observation_type,
            **wandb_configs
        }
    )

    # Set up logging
    log_file = os.path.join(experiment_dir, 'training.log')
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    logger = logging.getLogger(__name__)

    env_class = CentralizedGlosaEnv if glosa_config.getboolean('Simulation', 'centralized', fallback=False) else DecentralizedGlosaEnv
    env = env_class(glosa_config, sumo_path, experiment_name, 0, evaluator=None, benchmark_reward=None)
    
    agent = create_agent(
        config=glosa_config,
        env=env,
        experiment_name=experiment_name,
        observation_type=observation_type
        )
    model = agent.policy
    print(model)
    # Log number of parameters
    num_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Number of model parameters: {num_params:,}")
    
    # split the recordings into training, validation, and test
    train_epochs, val_epochs, test_epochs = split_dataset(dataset_path)

    # initialize the training dataset
    logger.info("Preparing the train dataset")
    train_dataset = BehaviorCloningDataset(
        dataset_path=dataset_path,
        epochs_to_use=train_epochs,
        centralized=glosa_config.getboolean('Simulation', 'centralized'),
        randomization_states=randomization_states,
        max_agents=glosa_config.getint('Multi_Agent', 'max_agents')
    )

    # initialize the validation dataset
    logger.info("Preparing the validation dataset")
    val_dataset = BehaviorCloningDataset(
        dataset_path=dataset_path,
        epochs_to_use=val_epochs,
        centralized=glosa_config.getboolean('Simulation', 'centralized'),
        randomization_states=randomization_states,
        max_agents=glosa_config.getint('Multi_Agent', 'max_agents')
    )

    # initialize the dataloaders
    train_dataloader = DataLoader(
        dataset=train_dataset,
        batch_size=config.getint('BehaviorCloning', 'batch_size'),
        shuffle=True,
        num_workers=0
    )

    val_dataloader = DataLoader(
        dataset=val_dataset,
        batch_size=config.getint('BehaviorCloning', 'batch_size'),
        shuffle=False,
        num_workers=0
    )

    # initialize the loss function
    loss_fn = torch.nn.MSELoss()

    # initialize the optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
    scheduler = WarmupCosineAnnealingLR(optimizer, total_steps=config.getint('BehaviorCloning', 'num_epochs'), warmup_steps=10, initial_lr=5e-4, cosine_annealing=True)

    # get the device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    # Training loop
    current_step = 0
    best_val_loss = float('inf')
    
    for epoch in range(config.getint('BehaviorCloning', 'num_epochs')):
        # Training phase
        model.train()
        epoch_loss = 0.0
        num_batches = 0
        
        for batch in tqdm.tqdm(train_dataloader, desc=f"Epoch {epoch + 1}/{config.getint('BehaviorCloning', 'num_epochs')}", mininterval=10.0):
            states, targets = batch
            targets = targets.unsqueeze(dim=1)

            # Move the states, actions, and targets to the device
            states = {k: v.to(device) for k, v in states.items()}
            targets = targets.to(device)
            
            # Reset the gradients
            optimizer.zero_grad()
            
            # Forward pass
            actions, value, log_std = model.forward(states, deterministic=True)
            
            # Compute loss
            if len(actions.shape) != len(targets.shape):
                actions = actions.unsqueeze(dim=1)
            loss = loss_fn(actions, targets)
            
            # Backward pass
            loss.backward()
            
            optimizer.step()
            
            # Update the step counter and loss
            current_step += 1
            epoch_loss += loss.item()
            num_batches += 1
        
        # Update the scheduler
        scheduler.step()
        
        # Calculate average training loss
        avg_train_loss = (epoch_loss / num_batches if num_batches > 0 else float('inf')) ** 0.5 # create RMSE to better interpret the loss

        current_lr = scheduler.get_last_lr()[0]
        logger.info(f"Learning rate: {current_lr}")
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        mean_diff = 0.0
        num_val_batches = 0
        
        with torch.no_grad():
            for batch in val_dataloader:
                states, targets = batch
                targets = targets.unsqueeze(dim=1)

                # Move the states, actions, and targets to the device
                states = {k: v.to(device) for k, v in states.items()}
                targets = targets.to(device)

                actions, _, _ = model.forward(states, deterministic=True)
                
                if len(actions.shape) != len(targets.shape):
                    actions = actions.unsqueeze(dim=1)
                loss = loss_fn(actions, targets)
                val_loss += loss.item()
                num_val_batches += 1

                # additionally get the mean difference between the actions and the targets where the agent needs to produce actions (i.e. target is not 0)
                mask = targets != 0
                mean_diff += torch.mean(torch.abs(actions[mask] - targets[mask]))
        
        # Calculate average validation loss
        avg_val_loss = (val_loss / num_val_batches if num_val_batches > 0 else float('inf')) ** 0.5 # create RMSE to better interpret the loss
        avg_mean_diff = (mean_diff / num_val_batches if num_val_batches > 0 else float('inf'))

        # Log metrics to wandb
        wandb.log({
            "epoch": epoch + 1,
            "learning_rate": current_lr,
            "train_loss": avg_train_loss,
            "val_loss": avg_val_loss,
            "mean_diff": avg_mean_diff
        })
        
        # Log metrics
        logger.info(f"Epoch {epoch + 1}")
        logger.info(f"  Training Loss: {avg_train_loss:.4f}")
        logger.info(f"  Validation Loss: {avg_val_loss:.4f}")
        logger.info(f"  Mean Difference: {avg_mean_diff:.4f}")
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            agent.save(os.path.join(experiment_dir, 'best_model'))
            logger.info(f"Saved new best model with validation loss: {best_val_loss:.4f}")
        
        # Save checkpoint
        if (epoch + 1) % 10 == 0:
            agent.save(os.path.join(experiment_dir, f'checkpoint_epoch_{epoch+1}'))

def prepare_wandb_configs(glosa_config):
    keys_to_remove = ['Evaluation', 'RL-Training', 'Reward', 'wandb', 'PPO', 'SAC', 'A2C', 'Architecture']
    config = deepcopy(glosa_config)
    for key in keys_to_remove:
        if key in config._sections.keys():
            del config._sections[key]
    wandb_configs = {}
    for key, value in config._sections.items():
        for k, v in value.items():
            wandb_configs[f"{key}/{k}"] = v
    return wandb_configs


def setup_experiment_directory(dataset_path):
        # Create a unique experiment name with timestamp
        timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
        experiment_name = f'bc_{dataset_path}_{timestamp}'
        
        # Set up experiment directory
        experiment_dir = os.path.join('behavior_cloning', 'training_runs', experiment_name)
        os.makedirs(experiment_dir, exist_ok=True)
        
        # Copy configuration files to experiment directory
        shutil.copy('behavior_cloning/behavior_cloning.ini', os.path.join(experiment_dir, 'behavior_cloning.ini'))
        shutil.copy(os.path.join('configs', 'rl_config.ini'), os.path.join(experiment_dir, 'rl_config.ini'))
        
        # Load GLOSA configuration
        glosa_config = configparser.ConfigParser()
        glosa_config.read('configs/glosa_config.ini')
        glosa_config = add_scenario_configs(glosa_config)

        # Load the recording config
        recording_config = configparser.ConfigParser()
        recording_config.read(os.path.join('behavior_cloning', 'datasets', dataset_path, 'record.ini'))
        
        # Get observation type and copy its config
        observation_type = recording_config.get('Recording', 'observation_type')
        observation_config_path = os.path.join('behavior_cloning', 'datasets', dataset_path, f'{observation_type}_config.ini')
        shutil.copy(observation_config_path, os.path.join(experiment_dir, f'{observation_type}_config.ini'))
        
        # Load observation and RL configs
        observation_config = configparser.ConfigParser()
        observation_config.read(os.path.join(experiment_dir, f'{observation_type}_config.ini'))
        
        rl_config = configparser.ConfigParser()
        rl_config.read(os.path.join(experiment_dir, 'rl_config.ini'))
        
        # Verify observation type consistency
        assert rl_config.get('RL-Agent', 'observation_type') == observation_type, \
            "The observation type in the RL config must match the observation type in the GLOSA config"
        
        # Update RL config with observation config sections
        rl_config._sections.update(observation_config._sections)
        glosa_config._sections.update(rl_config._sections)

        # copy the sumo files form the dataset to the experiment directory
        shutil.copytree(os.path.join('behavior_cloning', 'datasets', dataset_path, 'sumo'), os.path.join(experiment_dir, 'sumo'))
        sumo_path = os.path.join(experiment_dir, 'sumo')
        
        return experiment_name, experiment_dir, glosa_config, observation_type, sumo_path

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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--wandb", action="store_true", help="Enable online wandb logging")
    args = parser.parse_args()
    run_offline_training(wandb_online=args.wandb)