#!/usr/bin/env python3
"""
Wrapper script for pair generation.

Usage:
    python scripts/generate_pairs.py \
        --corpus data/processed/train/corpus.txt \
        --out data/processed/train/pairs.jsonl
"""

from src.data.pair_generation import main

if __name__ == "__main__":
    main()

