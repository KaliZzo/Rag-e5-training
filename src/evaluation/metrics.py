"""
Evaluation metrics for retrieval.
"""

import numpy as np
from typing import Dict, List, Set


def recall_at_k(retrieved: List[int], relevant: Set[int], k: int = 10) -> float:
    """
    Recall@K: Proportion of relevant items in top K.
    
    Args:
        retrieved: List of retrieved document IDs (ranked)
        relevant: Set of relevant document IDs
        k: Cut-off rank
    
    Returns:
        Recall@K score
    """
    if not relevant:
        return 0.0
    
    retrieved_at_k = set(retrieved[:k])
    hits = len(retrieved_at_k & relevant)
    
    return hits / len(relevant)


def precision_at_k(retrieved: List[int], relevant: Set[int], k: int = 10) -> float:
    """
    Precision@K: Proportion of relevant items among top K retrieved.
    
    Args:
        retrieved: List of retrieved document IDs (ranked)
        relevant: Set of relevant document IDs
        k: Cut-off rank
    
    Returns:
        Precision@K score
    """
    if k == 0:
        return 0.0
    
    retrieved_at_k = set(retrieved[:k])
    hits = len(retrieved_at_k & relevant)
    
    return hits / k


def mrr_score(retrieved: List[int], relevant: Set[int]) -> float:
    """
    Mean Reciprocal Rank: 1 / rank of first relevant item.
    
    Args:
        retrieved: List of retrieved document IDs (ranked)
        relevant: Set of relevant document IDs
    
    Returns:
        MRR score (0 if no relevant items found)
    """
    for rank, doc_id in enumerate(retrieved, 1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: List[int], relevant: Set[int], k: int = 10) -> float:
    """
    Normalized Discounted Cumulative Gain@K.
    
    Args:
        retrieved: List of retrieved document IDs (ranked)
        relevant: Set of relevant document IDs
        k: Cut-off rank
    
    Returns:
        NDCG@K score
    """
    # DCG
    dcg = 0.0
    for rank, doc_id in enumerate(retrieved[:k], 1):
        if doc_id in relevant:
            dcg += 1.0 / np.log2(rank + 1)
    
    # IDCG (ideal DCG - all relevant docs at top)
    idcg = 0.0
    for rank in range(1, min(len(relevant) + 1, k + 1)):
        idcg += 1.0 / np.log2(rank + 1)
    
    if idcg == 0.0:
        return 0.0
    
    return dcg / idcg


def map_score(retrieved: List[int], relevant: Set[int]) -> float:
    """
    Mean Average Precision.
    
    Args:
        retrieved: List of retrieved document IDs (ranked)
        relevant: Set of relevant document IDs
    
    Returns:
        MAP score
    """
    if not relevant:
        return 0.0
    
    precisions = []
    hits = 0
    
    for rank, doc_id in enumerate(retrieved, 1):
        if doc_id in relevant:
            hits += 1
            precisions.append(hits / rank)
    
    if not precisions:
        return 0.0
    
    return sum(precisions) / len(relevant)


def compute_metrics(
    retrieved: List[int],
    relevant: Set[int],
    k_values: List[int] = [1, 5, 10, 20, 100],
) -> Dict[str, float]:
    """
    Compute all retrieval metrics.
    
    Args:
        retrieved: List of retrieved document IDs (ranked)
        relevant: Set of relevant document IDs
        k_values: List of k values for metrics@k
    
    Returns:
        Dictionary of metric names and values
    """
    metrics = {}
    
    # MRR and MAP (no k)
    metrics["MRR"] = mrr_score(retrieved, relevant)
    metrics["MAP"] = map_score(retrieved, relevant)
    
    # Metrics@K
    for k in k_values:
        metrics[f"Recall@{k}"] = recall_at_k(retrieved, relevant, k)
        metrics[f"Precision@{k}"] = precision_at_k(retrieved, relevant, k)
        metrics[f"NDCG@{k}"] = ndcg_at_k(retrieved, relevant, k)
    
    return metrics


def average_metrics(all_metrics: List[Dict[str, float]]) -> Dict[str, float]:
    """
    Average metrics across multiple queries.
    
    Args:
        all_metrics: List of metric dictionaries
    
    Returns:
        Averaged metrics
    """
    if not all_metrics:
        return {}
    
    averaged = {}
    metric_names = all_metrics[0].keys()
    
    for name in metric_names:
        values = [m[name] for m in all_metrics]
        averaged[name] = np.mean(values)
    
    return averaged

