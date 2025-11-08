"""
Hard Negative Mining using BM25.

Finds hard negatives for each query using BM25 retrieval.

Usage:
    python -m src.data.hard_negatives \
        --corpus data/processed/train/corpus.txt \
        --pairs data/processed/train/pairs.jsonl \
        --out data/interim/negative_mining/train_bm25.jsonl \
        --num-negatives 2
"""

import argparse
import json
import logging
from pathlib import Path
from typing import List, Dict, Set

from rank_bm25 import BM25Okapi
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def load_corpus(corpus_path: Path) -> List[str]:
    """Load corpus from text file."""
    with open(corpus_path, 'r', encoding='utf-8') as f:
        passages = [line.strip() for line in f if line.strip()]
    return passages


def load_pairs(pairs_path: Path) -> List[Dict]:
    """Load query-passage pairs from JSONL."""
    pairs = []
    with open(pairs_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                pairs.append(json.loads(line))
    return pairs


def build_bm25_index(passages: List[str]) -> BM25Okapi:
    """Build BM25 index over passages."""
    logger.info("Building BM25 index...")
    
    # Tokenize passages (simple word splitting)
    tokenized_passages = [passage.split() for passage in passages]
    
    bm25 = BM25Okapi(tokenized_passages)
    
    logger.info(f"✓ BM25 index built with {len(passages)} passages")
    return bm25


def find_hard_negatives(
    query: str,
    positive_passage: str,
    bm25: BM25Okapi,
    all_passages: List[str],
    num_candidates: int = 20,
    num_negatives: int = 2,
) -> List[str]:
    """
    Find hard negatives for a query.
    
    Args:
        query: Query text
        positive_passage: The correct passage (to exclude)
        bm25: BM25 index
        all_passages: All passages in corpus
        num_candidates: Number of top candidates to retrieve
        num_negatives: Number of hard negatives to select
    
    Returns:
        List of hard negative passages
    """
    # Tokenize query
    tokenized_query = query.split()
    
    # Get top candidates
    scores = bm25.get_scores(tokenized_query)
    
    # Get top N indices
    top_indices = scores.argsort()[-num_candidates:][::-1]
    
    # Normalize positive passage for comparison (strip whitespace)
    positive_normalized = positive_passage.strip()
    
    # Filter out the positive passage and select hard negatives
    hard_negatives = []
    for idx in top_indices:
        candidate = all_passages[idx]
        candidate_normalized = candidate.strip()
        
        # Skip if it's the positive passage (exact or normalized match)
        if candidate_normalized == positive_normalized:
            continue
        
        # Skip very short passages (lower threshold for testing)
        if len(candidate.split()) < 10:
            continue
        
        hard_negatives.append(candidate)
        
        if len(hard_negatives) >= num_negatives:
            break
    
    return hard_negatives


def mine_hard_negatives(
    pairs: List[Dict],
    passages: List[str],
    bm25: BM25Okapi,
    num_negatives: int = 2,
) -> List[Dict]:
    """
    Mine hard negatives for all query-passage pairs.
    
    Args:
        pairs: List of query-passage pairs
        passages: All passages
        bm25: BM25 index
        num_negatives: Number of hard negatives per query
    
    Returns:
        List of augmented pairs with hard negatives
    """
    logger.info(f"Mining {num_negatives} hard negatives per query...")
    
    augmented_pairs = []
    
    for pair in tqdm(pairs, desc="Mining negatives"):
        query = pair["query"]
        positive = pair["positive"]
        
        # Find hard negatives
        hard_negs = find_hard_negatives(
            query=query,
            positive_passage=positive,
            bm25=bm25,
            all_passages=passages,
            num_negatives=num_negatives,
        )
        
        # Create augmented pair
        augmented_pair = {
            **pair,  # Keep original fields
            "hard_negatives": hard_negs,
            "num_hard_negatives": len(hard_negs),
        }
        
        augmented_pairs.append(augmented_pair)
    
    return augmented_pairs


def save_pairs(pairs: List[Dict], output_path: Path):
    """Save pairs to JSONL."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        for pair in pairs:
            f.write(json.dumps(pair, ensure_ascii=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description="Mine hard negatives using BM25")
    parser.add_argument(
        "--corpus",
        type=Path,
        required=True,
        help="Path to corpus.txt",
    )
    parser.add_argument(
        "--pairs",
        type=Path,
        required=True,
        help="Path to pairs.jsonl",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output path for augmented pairs with hard negatives",
    )
    parser.add_argument(
        "--num-negatives",
        type=int,
        default=2,
        help="Number of hard negatives per query (default: 2)",
    )
    parser.add_argument(
        "--num-candidates",
        type=int,
        default=20,
        help="Number of BM25 candidates to consider (default: 20)",
    )
    
    args = parser.parse_args()
    
    # Load corpus
    logger.info(f"Loading corpus from {args.corpus}...")
    passages = load_corpus(args.corpus)
    logger.info(f"✓ Loaded {len(passages)} passages")
    
    # Load pairs
    logger.info(f"Loading pairs from {args.pairs}...")
    pairs = load_pairs(args.pairs)
    logger.info(f"✓ Loaded {len(pairs)} pairs")
    
    # Build BM25 index
    bm25 = build_bm25_index(passages)
    
    # Mine hard negatives
    augmented_pairs = mine_hard_negatives(
        pairs=pairs,
        passages=passages,
        bm25=bm25,
        num_negatives=args.num_negatives,
    )
    
    # Save
    logger.info(f"Saving {len(augmented_pairs)} augmented pairs to {args.out}...")
    save_pairs(augmented_pairs, args.out)
    
    # Statistics
    total_hard_negs = sum(p["num_hard_negatives"] for p in augmented_pairs)
    avg_hard_negs = total_hard_negs / len(augmented_pairs) if augmented_pairs else 0
    
    logger.info("\n" + "="*60)
    logger.info("Hard Negative Mining Summary")
    logger.info("="*60)
    logger.info(f"Total queries:          {len(augmented_pairs)}")
    logger.info(f"Total hard negatives:   {total_hard_negs}")
    logger.info(f"Avg negatives/query:    {avg_hard_negs:.2f}")
    logger.info(f"\nOutput saved to: {args.out}")
    logger.info("✅ Hard negative mining completed!")


if __name__ == "__main__":
    main()

