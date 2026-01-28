import torch
from torch import nn
from typing import Tuple, Union, List, Dict

class DtseToActionCnn(nn.Module):
    def __init__(self, dtse_shape: Tuple[int, int], num_features: int, observation_type: str = 'dtse'):
        super(DtseToActionCnn, self).__init__()
        self.observation_type = observation_type
        self.conv_layers = nn.Sequential(
                nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, stride=1, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2, stride=2),
                
                nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2, stride=2),
                
                nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2, stride=2)
            )

        self.flatten_dim = self._get_flatten_dim(dtse_shape)
        
        self.mlp_head = nn.Sequential(
                nn.Linear(self.flatten_dim + num_features, 128),  
                nn.ReLU(),
                nn.Linear(128, 128),
                nn.ReLU(),
                nn.Linear(128, 64)
            )
    
    def forward(self, combined_features: Dict[str, torch.Tensor]) -> torch.Tensor:
        dtse_features = self.conv_layers(combined_features[self.observation_type].unsqueeze(1).float())
        dtse_features = dtse_features.view(-1, self.flatten_dim)

        other_features = torch.cat([combined_features[key] for key in combined_features if key != self.observation_type], dim=1)
        other_features = other_features.float()
        
        combined_features = self._merge_embeddings_and_features(dtse_features, other_features)

        output_action_embeddings = self.mlp_head(combined_features)
        
        return output_action_embeddings
    
    def _merge_embeddings_and_features(self, dtse_features: torch.Tensor, feature_vector: torch.Tensor) -> torch.Tensor:
        return torch.cat([dtse_features, feature_vector], dim=1)
    
    def _get_flatten_dim(self, shape):
        x = torch.rand(1, *shape).unsqueeze(1)
        x = self.conv_layers(x)
        return x.numel()

if __name__ == "__main__":
    batch_size = 32
    num_features = 10
    dtse_shape = (20,8)

    dtse = torch.rand(batch_size, *dtse_shape)
    feature_vector = torch.rand(batch_size, num_features)

    combined_features = {'dtse': dtse, 'feature': feature_vector}

    model = DtseToActionCnn(dtse_shape, num_features)

    output = model(combined_features)

    print(output)
