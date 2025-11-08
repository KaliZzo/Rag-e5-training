"""
Retrieval evaluation.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from tqdm import tqdm

from src.models.embedding_model import EmbeddingModel
from src.evaluation.metrics import compute_metrics, average_metrics
from src.utils.io import load_jsonl

logger = logging.getLogger(__name__)


class RetrievalEvaluator:
    """Evaluator for retrieval tasks."""
    
    def __init__(
        self,
        model_path: str,
        device: str = None,
    ):
        """
        Initialize evaluator.
        
        Args:
            model_path: Path to trained model
            device: Device (cuda/cpu/mps)
        """
        self.model_path = model_path
        
        # Load model
        logger.info(f"Loading model from {model_path}")
        self.model = EmbeddingModel(
            model_name=model_path,
            device=device,
        )
        logger.info(f"Model loaded on {self.model.device}")
    
    def load_test_data(
        self,
        test_pairs_path: Path,
    ) -> Tuple[List[str], List[str], List[int]]:
        """
        Load test pairs.
        
        Args:
            test_pairs_path: Path to test pairs.jsonl
        
        Returns:
            queries, corpus, relevant_doc_ids
        """
        logger.info(f"Loading test data from {test_pairs_path}")
        pairs_data = load_jsonl(test_pairs_path)
        
        queries = []
        corpus = []
        relevant_docs = []
        
        # Build corpus and query-relevant mapping
        doc_to_idx = {}
        
        for pair in pairs_data:
            query = pair["query"]
            positive = pair["positive"]
            
            # Add to corpus if not exists
            if positive not in doc_to_idx:
                doc_to_idx[positive] = len(corpus)
                corpus.append(positive)
            
            queries.append(query)
            relevant_docs.append(doc_to_idx[positive])
        
        logger.info(f"Loaded {len(queries)} queries and {len(corpus)} documents")
        return queries, corpus, relevant_docs
    
    def evaluate(
        self,
        queries: List[str],
        corpus: List[str],
        relevant_docs: List[int],
        batch_size: int = 32,
        k_values: List[int] = [1, 5, 10, 20, 100],
    ) -> Dict[str, float]:
        """
        Evaluate retrieval.
        
        Args:
            queries: List of query strings
            corpus: List of corpus passages
            relevant_docs: List of relevant doc indices for each query
            batch_size: Batch size for encoding
            k_values: K values for metrics@k
        
        Returns:
            Dictionary of averaged metrics
        """
        logger.info("Encoding corpus...")
        corpus_embeddings = self.model.encode_passages(
            corpus,
            batch_size=batch_size,
            show_progress_bar=True,
        )
        
        logger.info("Encoding queries...")
        query_embeddings = self.model.encode_queries(
            queries,
            batch_size=batch_size,
            show_progress_bar=True,
        )
        
        logger.info("Computing similarities and ranking...")
        all_metrics = []
        
        for i, query_emb in enumerate(tqdm(query_embeddings, desc="Evaluating")):
            # Compute similarities
            similarities = torch.matmul(
                query_emb.unsqueeze(0),
                corpus_embeddings.T
            ).squeeze(0)
            
            # Get ranked doc indices
            ranked_indices = torch.argsort(similarities, descending=True).cpu().numpy()
            
            # Get relevant doc
            relevant = {relevant_docs[i]}
            
            # Compute metrics
            metrics = compute_metrics(
                retrieved=ranked_indices.tolist(),
                relevant=relevant,
                k_values=k_values,
            )
            
            all_metrics.append(metrics)
        
        # Average across all queries
        avg_metrics = average_metrics(all_metrics)
        
        return avg_metrics
    
    def evaluate_from_file(
        self,
        test_pairs_path: Path,
        output_path: Path = None,
        batch_size: int = 32,
    ) -> Dict[str, float]:
        """
        Evaluate from test pairs file.
        
        Args:
            test_pairs_path: Path to test pairs
            output_path: Path to save results (optional)
            batch_size: Batch size
        
        Returns:
            Metrics dictionary
        """
        # Load data
        queries, corpus, relevant_docs = self.load_test_data(test_pairs_path)
        
        # Evaluate
        metrics = self.evaluate(
            queries=queries,
            corpus=corpus,
            relevant_docs=relevant_docs,
            batch_size=batch_size,
        )
        
        # Log results
        logger.info("\n" + "="*60)
        logger.info("Evaluation Results")
        logger.info("="*60)
        for name, value in sorted(metrics.items()):
            logger.info(f"{name:20s}: {value:.4f}")
        logger.info("="*60)
        
        # Save if requested
        if output_path:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(output_path, 'w') as f:
                json.dump(metrics, f, indent=2)
            
            logger.info(f"\nResults saved to: {output_path}")
        
        return metrics

