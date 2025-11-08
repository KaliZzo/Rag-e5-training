"""
Text preprocessing utilities.
Cleaning, normalization, passage splitting, and deduplication.
"""

import hashlib
import logging
import re
from typing import Dict, List, Set

import numpy as np

logger = logging.getLogger(__name__)


def clean_text(
    text: str,
    remove_html: bool = True,
    remove_urls: bool = True,
    normalize_whitespace: bool = True,
) -> str:
    """
    Clean and normalize text.
    
    Args:
        text: Input text
        remove_html: Remove HTML tags
        remove_urls: Remove URLs
        normalize_whitespace: Normalize whitespace
    
    Returns:
        Cleaned text
    """
    if not text:
        return ""
    
    # Remove HTML tags
    if remove_html:
        text = re.sub(r'<[^>]+>', '', text)
    
    # Remove URLs
    if remove_urls:
        text = re.sub(r'http[s]?://\S+', '', text)
        text = re.sub(r'www\.\S+', '', text)
    
    # Remove email addresses
    text = re.sub(r'\S+@\S+', '', text)
    
    # Remove excessive punctuation
    text = re.sub(r'[!?]{3,}', '!', text)
    text = re.sub(r'\.{4,}', '...', text)
    
    # Normalize whitespace
    if normalize_whitespace:
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()
    
    # Remove very short lines (likely artifacts)
    lines = text.split('\n')
    lines = [line.strip() for line in lines if len(line.strip()) > 10]
    text = '\n'.join(lines)
    
    return text


def split_into_passages(
    text: str,
    min_words: int = 80,
    max_words: int = 300,
    overlap_words: int = 20,
) -> List[str]:
    """
    Split text into passages of controlled length.
    
    Args:
        text: Input text
        min_words: Minimum words per passage
        max_words: Maximum words per passage
        overlap_words: Number of overlapping words between passages
    
    Returns:
        List of passages
    """
    if not text:
        return []
    
    # Split into sentences (handle Hebrew and English)
    sentences = re.split(r'(?<=[.!?])\s+', text)
    
    passages = []
    current_passage = []
    current_word_count = 0
    
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        
        words = sentence.split()
        word_count = len(words)
        
        # Add sentence to current passage
        current_passage.append(sentence)
        current_word_count += word_count
        
        # Check if we should create a passage
        if current_word_count >= min_words:
            # If we're at or beyond max_words, split here
            if current_word_count >= max_words:
                passage_text = ' '.join(current_passage)
                passages.append(passage_text)
                
                # Keep last few sentences for overlap
                if overlap_words > 0:
                    overlap_sentences = []
                    overlap_count = 0
                    for s in reversed(current_passage):
                        s_words = len(s.split())
                        if overlap_count + s_words <= overlap_words:
                            overlap_sentences.insert(0, s)
                            overlap_count += s_words
                        else:
                            break
                    current_passage = overlap_sentences
                    current_word_count = overlap_count
                else:
                    current_passage = []
                    current_word_count = 0
    
    # Add remaining text if it meets minimum
    if current_passage and current_word_count >= min_words:
        passage_text = ' '.join(current_passage)
        passages.append(passage_text)
    
    return passages


def compute_text_hash(text: str) -> str:
    """Compute MD5 hash of text for deduplication."""
    return hashlib.md5(text.encode('utf-8')).hexdigest()


def deduplicate_passages(
    passages: List[str],
    similarity_threshold: float = 0.95,
) -> List[str]:
    """
    Remove duplicate and near-duplicate passages.
    
    Args:
        passages: List of text passages
        similarity_threshold: Similarity threshold for deduplication (0-1)
    
    Returns:
        List of unique passages
    """
    if not passages:
        return []
    
    logger.info(f"Deduplicating {len(passages)} passages...")
    
    # Exact deduplication using hashes
    seen_hashes: Set[str] = set()
    unique_passages = []
    
    for passage in passages:
        text_hash = compute_text_hash(passage)
        if text_hash not in seen_hashes:
            seen_hashes.add(text_hash)
            unique_passages.append(passage)
    
    logger.info(f"After exact deduplication: {len(unique_passages)} passages")
    
    # Near-duplicate detection (simple version - can be improved with MinHash)
    if similarity_threshold < 1.0:
        # Use character n-grams for similarity
        final_passages = []
        seen_ngrams: List[Set[str]] = []
        
        for passage in unique_passages:
            # Create character 5-grams
            ngrams = set()
            cleaned = passage.lower().replace(' ', '')
            for i in range(len(cleaned) - 4):
                ngrams.add(cleaned[i:i+5])
            
            # Check similarity with existing passages
            is_duplicate = False
            for existing_ngrams in seen_ngrams:
                if ngrams and existing_ngrams:
                    overlap = len(ngrams & existing_ngrams)
                    union = len(ngrams | existing_ngrams)
                    similarity = overlap / union if union > 0 else 0
                    
                    if similarity >= similarity_threshold:
                        is_duplicate = True
                        break
            
            if not is_duplicate:
                final_passages.append(passage)
                seen_ngrams.append(ngrams)
        
        logger.info(f"After near-duplicate detection: {len(final_passages)} passages")
        return final_passages
    
    return unique_passages


def split_train_val_test(
    passages: List[str],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> Dict[str, List[str]]:
    """
    Split passages into train/val/test sets.
    
    Args:
        passages: List of text passages
        train_ratio: Ratio for training set
        val_ratio: Ratio for validation set
        test_ratio: Ratio for test set
        seed: Random seed
    
    Returns:
        Dictionary with 'train', 'val', 'test' keys
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "Ratios must sum to 1.0"
    
    # Shuffle passages
    rng = np.random.RandomState(seed)
    indices = np.arange(len(passages))
    rng.shuffle(indices)
    
    # Calculate split points
    n_total = len(passages)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    
    # Split indices
    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train + n_val]
    test_idx = indices[n_train + n_val:]
    
    # Create splits
    splits = {
        'train': [passages[i] for i in train_idx],
        'val': [passages[i] for i in val_idx],
        'test': [passages[i] for i in test_idx],
    }
    
    logger.info(f"Split into train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}")
    
    return splits

