import torch
import random
from typing import List, Tuple, Dict, Any, Optional
from torch.utils.data import Dataset
import pickle
import os
from collections import OrderedDict

class BehaviorCloningDataset(Dataset):
    def __init__(self, 
                 dataset_path: str, 
                 epochs_to_use: List[int], 
                 base_path: str = 'behavior_cloning/datasets',
                 randomization_states: List[str] = [],
                 prediction: Optional[int] = None):
        """
        Args:
            dataset_path (str): Relative path to the dataset folder.
            epochs_to_use (List[int]): List of epochs/recording identifiers to use.
            base_path (str): Base directory for datasets.
            randomization_states (List[str]): Keys in the state dict to be randomized.
            prediction (Optional[int]): The number of predictions the agent should make.
        """
        self.dataset_file = os.path.join(base_path, dataset_path, 'recording.pkl')
        self.randomization_states = randomization_states
        self.prediction = prediction
        if not os.path.exists(self.dataset_file):
            raise FileNotFoundError(f"Dataset file {self.dataset_file} does not exist.")
        
        # Load the raw pickle data
        with open(self.dataset_file, 'rb') as f:
            self.raw_data = pickle.load(f)
        
        # Prepare lists to store states and actions.
        self.data: Dict[str, List[Any]] = {'state': [], 'actions': []}
        
        # Loop over the raw data using only the specified epochs.
        for epoch in epochs_to_use:
            if epoch not in self.raw_data:
                continue
            data = self.raw_data[epoch]
            # Extend the lists for states and actions.
            if prediction is not None:
                # For prediction tasks, we need to exclude the last {prediction} states
                # since they don't have enough future actions for prediction
                self.data['state'].extend(data['state'][:-prediction])
                
                # Create sequences of future actions for each state
                # Each sequence contains the next {prediction} actions
                for i in range(len(data['action']) - prediction):
                    future_actions = data['action'][i:i + prediction]
                    future_actions = [int(action) for action in future_actions]
                    self.data['actions'].append(future_actions)
            else:
                self.data['state'].extend(data['state'])
                self.data['actions'].extend(data['action'])     
        
        print(f"Number of samples: {len(self.data['state'])}")

    def __len__(self) -> int:
        return len(self.data['state'])

    def __getitem__(self, idx: int) -> Tuple[OrderedDict, torch.Tensor]:
        """
        Returns:
            Tuple containing:
                - state (OrderedDict): A dictionary where each key maps to a tensor.
                - action (torch.Tensor): The action tensor.
        """
        # Retrieve state and convert each entry to a tensor.
        state = self.data['state'][idx]

        # remove the id from the state
        state.pop('id', None)

        state_tensor = {key: torch.tensor(value, dtype=torch.float32)
                        for key, value in state.items()}

        # Apply randomization for specified state keys.
        for rand_key in self.randomization_states:
            if rand_key in state_tensor:
                state_tensor[rand_key] = torch.rand_like(state_tensor[rand_key], dtype=state_tensor[rand_key].dtype)

        # Pad the action to be the same length for all items (i.e. max number of agents)
        action = self.data['actions'][idx]
        action = torch.tensor(action, dtype=torch.float32)

        return state_tensor, action

    @staticmethod
    def collate_fn(batch: List[Tuple[OrderedDict, torch.Tensor]]) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        """
        Custom collate function to combine a list of (state, action) samples into a batch.
        
        Args:
            batch (List[Tuple[OrderedDict, torch.Tensor]]): List of tuples from __getitem__.
        
        Returns:
            A tuple with:
                - collated_states (dict): A dictionary with each key mapping to a batched tensor.
                - collated_actions (torch.Tensor): Batched tensor of actions.
                
        Assumes that every state dictionary has the same keys.
        """
        states, actions = zip(*batch)
        collated_states: Dict[str, torch.Tensor] = {}
        # For each key, stack the corresponding tensors from each sample.
        for key in states[0].keys():
            collated_states[key] = torch.stack([s[key] for s in states], dim=0)
        collated_actions = torch.stack(actions, dim=0)
        return collated_states, collated_actions


def split_dataset(dataset_path: str, train_val_test: List[float]=[0.8, 0.1, 0.1], base_path: str='behavior_cloning/datasets'):
    with open(os.path.join(base_path, dataset_path, 'recording.pkl'), 'rb') as f:
        data = pickle.load(f)
    
    epochs = list(data.keys())
    random.shuffle(epochs)
    num_epochs = len(epochs)
    
    train_epochs = epochs[:int(train_val_test[0] * num_epochs)]
    val_epochs = epochs[int(train_val_test[0] * num_epochs):int((train_val_test[0] + train_val_test[1]) * num_epochs)]
    test_epochs = epochs[int((train_val_test[0] + train_val_test[1]) * num_epochs):]
    
    return train_epochs, val_epochs, test_epochs

def itemize_states(states: list):
    """
    The states are saved as a numpy array, this function will convert it to a list of lists.
    """
    itemized_states = []
    for state in states:
        itemized_states.append(list(state.values())[0].squeeze().tolist())
    return itemized_states