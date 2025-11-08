#!/usr/bin/env python3
"""
Build FAISS index for production serving.

Usage:
    python scripts/build_index.py \
        --model-dir models/production/v1.0.0/model \
        --corpus data/processed/train/corpus.txt data/processed/val/corpus.txt \
        --output models/production/v1.0.0/index \
        --index-type flat
"""

import argparse
import logging
from pathlib import Path

from src.serving.index_builder import IndexBuilder

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Build FAISS index")
    parser.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="Path to model directory",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        nargs="+",
        required=True,
        help="Path(s) to corpus files (can specify multiple)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output directory for index",
    )
    parser.add_argument(
        "--index-type",
        type=str,
        choices=["flat", "ivf", "hnsw"],
        default="flat",
        help="Index type (default: flat)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for encoding",
    )
    
    args = parser.parse_args()
    
    logger.info("="*60)
    logger.info("Building FAISS Index")
    logger.info("="*60)
    logger.info(f"Model: {args.model_dir}")
    logger.info(f"Corpus files: {[str(p) for p in args.corpus]}")
    logger.info(f"Output: {args.output}")
    logger.info(f"Index type: {args.index_type}")
    logger.info("="*60)
    logger.info("")
    
    # Build index
    builder = IndexBuilder(model_path=str(args.model_dir))
    
    builder.build_and_save(
        corpus_paths=args.corpus,
        output_dir=args.output,
        index_type=args.index_type,
        batch_size=args.batch_size,
    )
    
    logger.info("\n" + "="*60)
    logger.info("✅ Index built successfully!")
    logger.info("="*60)
    logger.info(f"\nTo serve:")
    logger.info(f"  MODEL_PATH={args.model_dir} \\")
    logger.info(f"  INDEX_PATH={args.output} \\")
    logger.info(f"  python scripts/serve.py")


if __name__ == "__main__":
    main()

