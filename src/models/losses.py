"""
Custom loss functions for embedding training.
"""

import torch
import torch.nn.functional as F
from sentence_transformers import losses


class MultipleNegativesRankingLossWithHardNegatives(losses.MultipleNegativesRankingLoss):
    """
    Extended MultipleNegativesRankingLoss that supports hard negatives.
    
    For each (query, positive, hard_negatives) tuple:
    - Uses in-batch negatives
    - Adds hard negatives to the negative pool
    """
    
    def __init__(
        self,
        model,
        scale: float = 20.0,
        similarity_fct=None,
    ):
        super().__init__(model, scale=scale, similarity_fct=similarity_fct)
    
    def forward(self, sentence_features, labels):
        """
        Forward pass with hard negatives support.
        
        sentence_features: List of [query_features, positive_features, (optional) hard_neg_features]
        """
        return super().forward(sentence_features, labels)


def get_loss_function(loss_name: str, model, **kwargs):
    """
    Get loss function by name.
    
    Args:
        loss_name: Loss function name
        model: The model
        **kwargs: Additional arguments for loss
    
    Returns:
        Loss function
    """
    if loss_name == "MultipleNegativesRankingLoss":
        return losses.MultipleNegativesRankingLoss(
            model=model,
            scale=kwargs.get("temperature", 20.0),
        )
    
    elif loss_name == "MultipleNegativesRankingLossWithHardNegatives":
        return MultipleNegativesRankingLossWithHardNegatives(
            model=model,
            scale=kwargs.get("temperature", 20.0),
        )
    
    elif loss_name == "ContrastiveLoss":
        return losses.ContrastiveLoss(
            model=model,
            distance_metric=kwargs.get("distance_metric", losses.SiameseDistanceMetric.COSINE_DISTANCE),
            margin=kwargs.get("margin", 0.5),
        )
    
    elif loss_name == "CosineSimilarityLoss":
        return losses.CosineSimilarityLoss(model=model)
    
    else:
        raise ValueError(f"Unknown loss function: {loss_name}")

