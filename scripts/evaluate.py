#!/usr/bin/env python3
"""
Evaluation script for embedding models.

Usage:
    python scripts/evaluate.py \
        --model-dir models/production/v1.0.0/model \
        --test-pairs data/processed/test/pairs.jsonl \
        --output models/production/v1.0.0/metrics.json
    
    # With Hydra
    python scripts/evaluate.py \
        model_dir=models/checkpoints/e5_he_baseline \
        test_pairs=data/processed/test/pairs.jsonl
"""

import argparse
import logging
from pathlib import Path

from src.evaluation.retrieval_eval import RetrievalEvaluator
from src.utils.logging import setup_logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Evaluate embedding model")
    parser.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="Path to model directory",
    )
    parser.add_argument(
        "--test-pairs",
        type=Path,
        default=Path("data/processed/test/pairs.jsonl"),
        help="Path to test pairs",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output path for metrics (optional)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for encoding",
    )
    
    args = parser.parse_args()
    
    # Validate inputs
    if not args.model_dir.exists():
        raise FileNotFoundError(f"Model not found: {args.model_dir}")
    
    if not args.test_pairs.exists():
        raise FileNotFoundError(f"Test pairs not found: {args.test_pairs}")
    
    # Set default output path if not provided
    if args.output is None:
        args.output = args.model_dir.parent / "metrics.json"
    
    logger.info("="*60)
    logger.info("Embedding Model Evaluation")
    logger.info("="*60)
    logger.info(f"Model: {args.model_dir}")
    logger.info(f"Test data: {args.test_pairs}")
    logger.info(f"Output: {args.output}")
    logger.info("="*60)
    logger.info("")
    
    # Initialize evaluator
    evaluator = RetrievalEvaluator(
        model_path=str(args.model_dir),
    )
    
    # Evaluate
    metrics = evaluator.evaluate_from_file(
        test_pairs_path=args.test_pairs,
        output_path=args.output,
        batch_size=args.batch_size,
    )
    
    logger.info("\n✅ Evaluation completed!")
    
    # Print key metrics
    key_metrics = ["MRR", "Recall@10", "NDCG@10"]
    logger.info("\nKey Metrics:")
    for metric in key_metrics:
        if metric in metrics:
            logger.info(f"  {metric}: {metrics[metric]:.4f}")


if __name__ == "__main__":
    main()

