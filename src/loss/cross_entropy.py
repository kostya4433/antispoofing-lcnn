import torch
from torch import nn


class CrossEntropyLossWrapper(nn.Module):
    """
    Cross-Entropy loss with optional class weights.

    The train partition of ASVspoof 2019 LA is heavily imbalanced
    (~1:9 bonafide to spoof), so we up-weight the bonafide class.
    """

    def __init__(self, class_weights=None):
        """
        Args:
            class_weights (list | None): weights for classes
                [spoof, bonafide]. If None, no weighting is applied.
        """
        super().__init__()
        if class_weights is not None:
            class_weights = torch.tensor(class_weights, dtype=torch.float)
        self.loss = nn.CrossEntropyLoss(weight=class_weights)

    def forward(self, logits: torch.Tensor, labels: torch.Tensor, **batch):
        """
        Args:
            logits (Tensor): model output predictions (B, 2).
            labels (Tensor): ground-truth labels (B,).
        Returns:
            losses (dict): dict containing calculated loss functions.
        """
        return {"loss": self.loss(logits, labels)}
