#!/usr/bin/env python3
"""
Wrapper script for hard negative mining.

Usage:
    python scripts/mine_hard_negatives.py \
        --corpus data/processed/train/corpus.txt \
        --pairs data/processed/train/pairs.jsonl \
        --out data/interim/negative_mining/train_bm25.jsonl
"""

from src.data.hard_negatives import main

if __name__ == "__main__":
    main()

