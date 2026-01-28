import torch

import torch.nn as nn

class ClassificationLoss(nn.Module):
    def __init__(self):
        super(ClassificationLoss, self).__init__()
        self.criterion = nn.CrossEntropyLoss()  # Built-in PyTorch loss for multi-class classification

    def forward(self, outputs, targets):
        """
        Computes the loss.

        :param outputs: Logits from the model of shape (batch_size, num_classes)
        :param targets: Ground-truth labels of shape (batch_size), each label is in range [0, num_classes-1]
        :return: Computed loss
        """
        return self.criterion(outputs, targets)

class RegressionLoss(nn.Module):
    def __init__(self):
        super(RegressionLoss, self).__init__()
        self.criterion = nn.MSELoss()  # Mean Squared Error loss for regression tasks

    def forward(self, outputs, targets):
        """
        Computes the regression loss.

        :param outputs: Predictions from the model of shape (batch_size, output_dim)
        :param targets: Ground-truth values of shape (batch_size, output_dim)
        :return: Computed loss
        """
        return self.criterion(outputs, targets)

def get_accuracy(predictions: torch.Tensor, targets: torch.Tensor, topk: tuple = (1,), num_classes: int = 4) -> dict:
    """
    Computes the accuracy over the k top predictions for the specified values of k.
    
    :param predictions: Model output logits of shape (batch_size, num_classes)
    :param targets: Ground-truth labels of shape (batch_size)
    :param topk: Tuple of k values for which to compute the accuracy. Default: (1,)
    :param num_classes: Total number of classes. Default: 4
    :return: Dictionary with top-k accuracies
    """
    with torch.no_grad():
        maxk = max(topk)
        maxk = min(maxk, num_classes)
        batch_size = targets.size(0)

        # Get top-k predictions
        _, pred = predictions.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(targets.view(1, -1).expand_as(pred))

        # Calculate accuracies for each k
        res = {}
        for k in topk:
            if k <= maxk:
                correct_k = correct[:k].reshape(-1).float().sum(0)
                res[f'top_{k}_accuracy'] = (correct_k * 100.0 / batch_size).item()
        
        return res

# Example usage:
if __name__ == "__main__":
    # Dummy data
    outputs = torch.randn(10, 4, requires_grad=True)  # Batch size of 10, 4 classes
    targets = torch.randint(0, 4, (10,))  # Batch size of 10, class labels

    # Initialize loss function
    loss_fn = ClassificationLoss()

    # Calculate loss
    loss = loss_fn(outputs, targets)
    print(f'Loss: {loss.item()}')
    
    # Calculate accuracy
    accuracy = get_accuracy(outputs, targets)
    print(f'Accuracy: {accuracy}')