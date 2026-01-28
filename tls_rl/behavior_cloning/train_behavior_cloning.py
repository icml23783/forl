import os
import torch
import tqdm
import wandb
from torch.utils.data import DataLoader
import configparser
import sys
import logging
import ast
from copy import deepcopy
import argparse
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from behavior_cloning.bc_utils import WarmupCosineAnnealingLR, setup_experiment_directory
from behavior_cloning.behavior_cloning_utils.dataset import BehaviorCloningDataset, split_dataset
from utilss.agent import create_agent
from SUMO_gym.environment import SumoPhaseTlEnv
from utilss.utils_ import read_config_file, convert_to_interpreted_dict, add_prediction_configs
from utilss.tl import get_tl_infos

"""
This script can be used to train the rl agent in an offline (supevised) manner. This can be seen as a behavior cloning approach.
We thereby intent the behavior cloning of different observation spaces. I.e pre-training the agent from the actions of an simple observation space.
Aditionally, an predictive agent can be trained with setting the prediction flag to True.
"""

def run_offline_training(config, prediction: bool = False, wandb_log: bool = False):
    config = read_config_file('behavior_cloning/behavior_cloning.ini')
    dataset_path = config.get('BehaviorCloning', 'dataset')
    randomization_states = ast.literal_eval(config.get('BehaviorCloning', 'randomization_states'))
    
    # Call the function to set up the experiment directory and get the sumo path
    experiment_name, experiment_dir, target_config, observation_type, sumo_path = setup_experiment_directory(dataset_path)
    wandb_configs = {} #prepare_wandb_configs(target_config)

    # Initialize wandb
    wandb.init(
        project="tls_bc" if not prediction else "tls_bc_prediction",
        name=experiment_name,
        mode="disabled" if not wandb_log else "online",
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

    # create the environment
    tl_phases, tl_indexes = get_tl_infos(sumo_path, tls_id='J2')
    traffic_light = {'J2': {'phases': tl_phases, 'indexes': tl_indexes}}
    env = SumoPhaseTlEnv(target_config, traffic_light, sumo_path, 0, evaluator=None, benchmark_reward=None)

    agent = create_agent(
        config=target_config,
        env=env,
        experiment_name=experiment_name,
        observation_type=observation_type,
        base_path='behavior_cloning/training_runs'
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
        randomization_states=randomization_states,
        prediction=target_config.getint('prediction', 'horizon') if prediction else None
    )

    # initialize the validation dataset
    logger.info("Preparing the validation dataset")
    val_dataset = BehaviorCloningDataset(
        dataset_path=dataset_path,
        epochs_to_use=val_epochs,
        randomization_states=randomization_states,
        prediction=target_config.getint('prediction', 'horizon') if prediction else None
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
    loss_fn = torch.nn.CrossEntropyLoss()   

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
        # Validation phase
        model.eval()
        val_loss = 0.0
        if prediction is not None:
            mean_accuracy = [0.0] * target_config.getint('prediction', 'horizon')
        else:
            mean_accuracy = 0.0
        num_val_batches = 0
        
        with torch.no_grad():
            for batch in val_dataloader:
                states, targets = batch
                targets = targets.unsqueeze(dim=1)

                # Move the states, actions, and targets to the device
                states = {k: v.to(device) for k, v in states.items()}
                targets = targets.to(device).to(torch.long)
                
                if hasattr(model, 'get_logits'):
                    logits = model.get_logits(states)
                else:
                    features = model.extract_features(states)
                    latent_pi, _ = model.mlp_extractor(features)
                    logits = model.action_net(latent_pi)
                if prediction is not None:
                    logits = logits.view(-1, target_config.getint('prediction', 'horizon'), len(env.action_space))
                    targets = targets.squeeze(dim=1)
                    loss = 0
                    for i in range(target_config.getint('prediction', 'horizon')):
                        loss += loss_fn(logits[:, i, :], targets[:, i])
                else:
                    if len(logits.shape) != len(targets.shape):
                        logits = logits.unsqueeze(dim=1)
                    loss = loss_fn(logits, targets.squeeze(dim=-1))
                val_loss += loss.item()
                num_val_batches += 1

                actions = model._predict(states, deterministic=True).detach().cpu().unsqueeze(dim=-1)

                # additionally get the mean accuracy
                if prediction is not None:
                    actions = actions.squeeze()
                    accuracy = (actions.cpu() == targets.cpu()).float().mean(dim=0)
                    for i in range(target_config.getint('prediction', 'horizon')):
                        mean_accuracy[i] += accuracy[i].item()
                else:
                    accuracy = (actions == targets.cpu().squeeze(dim=-1)).float().mean()
                    mean_accuracy += accuracy.item()
        
        # Calculate average validation loss
        avg_val_loss = (val_loss / num_val_batches if num_val_batches > 0 else float('inf')) ** 0.5 # create RMSE to better interpret the loss
        if prediction is not None:
            avg_mean_accuracy = {}
            for i in range(target_config.getint('prediction', 'horizon')):
                avg_mean_accuracy[f'mean_accuracy_{i}'] = (mean_accuracy[i] / num_val_batches if num_val_batches > 0 else float('inf'))
        else:
            avg_mean_accuracy = (mean_accuracy / num_val_batches if num_val_batches > 0 else float('inf'))

        
        # Training phase
        model.train()
        epoch_loss = 0.0
        num_batches = 0
        
        for batch in tqdm.tqdm(train_dataloader, desc=f"Epoch {epoch + 1}/{config.getint('BehaviorCloning', 'num_epochs')}", mininterval=10.0):
            states, targets = batch
            targets = targets.unsqueeze(dim=1)

            # Move the states, actions, and targets to the device
            states = {k: v.to(device) for k, v in states.items()}
            targets = targets.to(device).to(torch.long) 
            
            # Reset the gradients
            optimizer.zero_grad()
            
            # Forward pass
            if hasattr(model, 'get_logits'):
                logits = model.get_logits(states)
            else:
                features = model.extract_features(states)
                latent_pi, _ = model.mlp_extractor(features)
                logits = model.action_net(latent_pi)
            
            # Compute loss
            if prediction is not None:
                logits = logits.view(-1, target_config.getint('prediction', 'horizon'), len(env.action_space))
                targets = targets.squeeze(dim=1)
                loss = 0
                for i in range(target_config.getint('prediction', 'horizon')):
                    loss += loss_fn(logits[:, i, :], targets[:, i])
            else:
                if len(logits.shape) != len(targets.shape):
                    logits = logits.unsqueeze(dim=1)
                loss = loss_fn(logits, targets.squeeze(dim=-1))
            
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

        # Log metrics to wandb
        wandb.log({
            "epoch": epoch + 1,
            "learning_rate": current_lr,
            "train_loss": avg_train_loss,
            "val_loss": avg_val_loss,
        })

        if prediction is not None:
            for i in range(target_config.getint('prediction', 'horizon')):
                wandb.log({
                    f"mean_accuracy_{i}": avg_mean_accuracy[f'mean_accuracy_{i}']
                })
        else:
            wandb.log({
                "mean_accuracy": avg_mean_accuracy
            })
        # Log metrics
        logger.info(f"Epoch {epoch + 1}")
        logger.info(f"  Training Loss: {avg_train_loss:.4f}")
        logger.info(f"  Validation Loss: {avg_val_loss:.4f}")
        if prediction is not None:
            for i in range(target_config.getint('prediction', 'horizon')):
                logger.info(f"  Mean Accuracy {i}: {avg_mean_accuracy[f'mean_accuracy_{i}']:.4f}")
        else:
            logger.info(f"  Mean Accuracy: {avg_mean_accuracy:.4f}")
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train behavior cloning model')
    parser.add_argument(
        '--prediction',
        action='store_true',
        help='If True, generate a predictive agent'
    )
    parser.add_argument(
        '--wandb',
        action='store_true',
        help='If True, log the results to wandb'
    )
    args = parser.parse_args()
    args.prediction = True
    run_offline_training(config='configs/offline_train.ini', prediction=args.prediction, wandb_log=args.wandb)
