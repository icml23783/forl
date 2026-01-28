import torch
from torch import nn
from typing import Tuple, Union, List

import torch
import torch.nn.functional as F
from typing import List

def process_raw_traffic(
    raw_traffic_data: torch.Tensor,
    items: List[str],
    max_speed=50,
    max_distance=100,
    max_tl_index=4
) -> torch.Tensor:
    """
    Convert raw traffic data to a processed tensor suitable for the model.

    Args:
        raw_traffic_data (torch.Tensor): Raw traffic data, shape [batch_size, num_vehicles, num_features].
        items (List[str]): List of feature names in the order they appear in the raw traffic data.
        max_speed (float): Maximum speed value for scaling.
        max_distance (float): Maximum distance value for scaling.
        max_tl_index (int): Number of traffic light indices for one-hot encoding.

    Returns:
        torch.Tensor: Processed tensor, shape [batch_size, num_vehicles, num_processed_features].
    """
    batch_size, num_vehicles, num_features = raw_traffic_data.shape
    assert num_features == len(items), "Number of features in raw_traffic_data and length of items should be the same."

    processed_features = []

    for idx, item in enumerate(items):
        value = raw_traffic_data[:, :, idx]  # Shape: [batch_size, num_vehicles]
        if item == "speed":
            scaled_value = scale_values(value, 0, max_speed)
            processed_features.append(scaled_value.unsqueeze(-1))  # Keep feature dimension
        elif item == "distance":
            scaled_value = scale_values(value, 0, max_distance)
            processed_features.append(scaled_value.unsqueeze(-1))  # Keep feature dimension
        elif item == "tl_index":
            # One-hot encode tl_index
            one_hot_index = F.one_hot(value.long(), num_classes=max_tl_index)
            # Shape: [batch_size, num_vehicles, num_classes]
            processed_features.append(one_hot_index.float())
        else:
            raise ValueError(f"Unknown item: {item}")

    # Concatenate all processed features along the feature dimension
    # The features are concatenated along the last dimension
    processed_tensor = torch.cat(processed_features, dim=-1)  # Shape: [batch_size, num_vehicles, num_processed_features]

    return processed_tensor

def scale_values(
    values: torch.Tensor,
    min_value: float,
    max_value: float,
    new_min: float = 0.0,
    new_max: float = 1.0
) -> torch.Tensor:
    """
    Scale values from one range to another.

    Args:
        values (torch.Tensor): Values to scale, shape can be any.
        min_value (float): Minimum value of the original range.
        max_value (float): Maximum value of the original range.
        new_min (float): Minimum value of the new range.
        new_max (float): Maximum value of the new range.

    Returns:
        torch.Tensor: Scaled values, same shape as input.
    """
    scaled = (values - min_value) / (max_value - min_value)
    scaled = scaled * (new_max - new_min) + new_min
    return scaled