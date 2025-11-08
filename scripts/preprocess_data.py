#!/usr/bin/env python3
"""
Data Preprocessing Pipeline
Extracts, cleans, and splits Hebrew text data for training.

Usage:
    python scripts/preprocess_data.py
    python scripts/preprocess_data.py data.source=oscar
    python scripts/preprocess_data.py data.min_words=80 data.max_words=300
"""

import logging
from pathlib import Path
from typing import Dict, List

import hydra
from omegaconf import DictConfig

from src.data.extractors import extract_documents
from src.data.preprocessing import (
    clean_text,
    split_into_passages,
    deduplicate_passages,
    split_train_val_test,
)
from src.utils.io import save_jsonl, save_json, save_text
from src.utils.logging import setup_logging

logger = logging.getLogger(__name__)


def compute_statistics(passages: List[str]) -> Dict:
    """Compute corpus statistics."""
    word_counts = [len(p.split()) for p in passages]
    char_counts = [len(p) for p in passages]
    
    return {
        "num_passages": len(passages),
        "total_words": sum(word_counts),
        "total_chars": sum(char_counts),
        "avg_words_per_passage": sum(word_counts) / len(passages) if passages else 0,
        "avg_chars_per_passage": sum(char_counts) / len(passages) if passages else 0,
        "min_words": min(word_counts) if word_counts else 0,
        "max_words": max(word_counts) if word_counts else 0,
    }


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig):
    """Main preprocessing pipeline."""
    setup_logging(cfg.logging.level)
    logger.info("Starting data preprocessing pipeline")
    
    # Setup paths
    raw_dir = Path(cfg.data.raw_dir)
    interim_dir = Path(cfg.data.interim_dir)
    processed_dir = Path(cfg.data.processed_dir)
    
    # Create directories
    (interim_dir / "extracted_texts").mkdir(parents=True, exist_ok=True)
    for split in ["train", "val", "test"]:
        (processed_dir / split).mkdir(parents=True, exist_ok=True)
    
    # Step 1: Extract documents from raw sources
    logger.info(f"Extracting documents from {raw_dir}")
    documents = extract_documents(
        raw_dir,
        output_dir=interim_dir / "extracted_texts",
        formats=cfg.data.input_formats,
    )
    logger.info(f"Extracted {len(documents)} documents")
    
    # Step 2: Clean and preprocess
    logger.info("Cleaning and preprocessing texts")
    cleaned_docs = []
    for doc in documents:
        cleaned_text = clean_text(
            doc["text"],
            remove_html=cfg.data.preprocessing.remove_html,
            remove_urls=cfg.data.preprocessing.remove_urls,
            normalize_whitespace=cfg.data.preprocessing.normalize_whitespace,
        )
        if cleaned_text:
            cleaned_docs.append({
                "text": cleaned_text,
                "source": doc.get("source", "unknown"),
                "metadata": doc.get("metadata", {}),
            })
    logger.info(f"Cleaned {len(cleaned_docs)} documents")
    
    # Step 3: Split into passages (80-300 words)
    logger.info(f"Splitting into passages ({cfg.data.min_words}-{cfg.data.max_words} words)")
    all_passages = []
    for doc in cleaned_docs:
        passages = split_into_passages(
            doc["text"],
            min_words=cfg.data.min_words,
            max_words=cfg.data.max_words,
            overlap_words=cfg.data.overlap_words,
        )
        all_passages.extend(passages)
    logger.info(f"Created {len(all_passages)} passages")
    
    # Step 4: Deduplicate
    logger.info("Deduplicating passages")
    unique_passages = deduplicate_passages(
        all_passages,
        similarity_threshold=cfg.data.dedup_threshold,
    )
    logger.info(f"After deduplication: {len(unique_passages)} passages")
    
    # Step 5: Split into train/val/test
    logger.info(f"Splitting into train/val/test ({cfg.data.train_ratio}/{cfg.data.val_ratio}/{cfg.data.test_ratio})")
    splits = split_train_val_test(
        unique_passages,
        train_ratio=cfg.data.train_ratio,
        val_ratio=cfg.data.val_ratio,
        test_ratio=cfg.data.test_ratio,
        seed=cfg.seed,
    )
    
    # Step 6: Save to disk
    for split_name, passages in splits.items():
        split_dir = processed_dir / split_name
        
        # Save corpus.txt
        corpus_path = split_dir / "corpus.txt"
        save_text(corpus_path, passages)
        logger.info(f"Saved {split_name} corpus: {corpus_path} ({len(passages)} passages)")
        
        # Compute and save statistics (for train only)
        if split_name == "train":
            stats = compute_statistics(passages)
            stats_path = split_dir / "stats.json"
            save_json(stats_path, stats)
            logger.info(f"Saved statistics: {stats_path}")
            logger.info(f"  Total passages: {stats['num_passages']}")
            logger.info(f"  Total words: {stats['total_words']:,}")
            logger.info(f"  Avg words/passage: {stats['avg_words_per_passage']:.1f}")
    
    logger.info("Preprocessing pipeline completed successfully!")


if __name__ == "__main__":
    main()

