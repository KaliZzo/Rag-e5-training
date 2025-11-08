#!/usr/bin/env python3
"""
Download OSCAR Hebrew corpus from HuggingFace.

Usage:
    python scripts/download_oscar.py
    python scripts/download_oscar.py --output data/raw/docs/oscar_hebrew.jsonl
    python scripts/download_oscar.py --split train --max-samples 100000
"""

import argparse
import logging
from pathlib import Path

from datasets import load_dataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def download_oscar(
    output_path: Path,
    split: str = "train",
    max_samples: int = None,
):
    """
    Download OSCAR Hebrew corpus.
    
    Args:
        output_path: Path to save the dataset
        split: Dataset split (train/validation)
        max_samples: Maximum number of samples to download (None for all)
    """
    logger.info(f"Downloading OSCAR Hebrew corpus (split={split})...")
    
    # Load dataset
    dataset = load_dataset(
        "oscar-corpus/OSCAR-2301",
        "he",
        split=split,
        streaming=False,
    )
    
    logger.info(f"Downloaded {len(dataset)} documents")
    
    # Limit samples if requested
    if max_samples and max_samples < len(dataset):
        logger.info(f"Limiting to {max_samples} samples")
        dataset = dataset.select(range(max_samples))
    
    # Save to JSONL
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Saving to {output_path}...")
    dataset.to_json(output_path, orient="records", lines=True, force_ascii=False)
    
    logger.info(f"✓ Saved {len(dataset)} documents to {output_path}")
    
    # Print statistics
    total_chars = sum(len(doc["text"]) for doc in dataset)
    total_words = sum(len(doc["text"].split()) for doc in dataset)
    logger.info(f"  Total characters: {total_chars:,}")
    logger.info(f"  Total words: {total_words:,}")
    logger.info(f"  Avg words/doc: {total_words / len(dataset):.1f}")


def main():
    parser = argparse.ArgumentParser(description="Download OSCAR Hebrew corpus")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw/docs/oscar_hebrew.jsonl"),
        help="Output path for JSONL file",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        choices=["train", "validation"],
        help="Dataset split to download",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Maximum number of samples to download (default: all)",
    )
    
    args = parser.parse_args()
    
    download_oscar(
        output_path=args.output,
        split=args.split,
        max_samples=args.max_samples,
    )


if __name__ == "__main__":
    main()

