"""
Query-Passage Pair Generation.

Generates natural Hebrew queries for each passage using templates or LLM.

Usage:
    python -m src.data.pair_generation \
        --corpus data/processed/train/corpus.txt \
        --out data/processed/train/pairs.jsonl \
        --queries-per-passage 2

    # With LLM (optional)
    python -m src.data.pair_generation \
        --corpus data/processed/train/corpus.txt \
        --out data/processed/train/pairs.jsonl \
        --use-llm \
        --model gpt-3.5-turbo
"""

import argparse
import json
import logging
import random
from pathlib import Path
from typing import List, Dict, Optional

from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# Hebrew query templates for different domains
HEBREW_TEMPLATES = [
    # General questions
    "מה זה {topic}?",
    "איך {action}?",
    "מדוע {reason}?",
    "מתי {time}?",
    "איפה {location}?",
    "מי {person}?",
    
    # Explanations
    "הסבר על {topic}",
    "מידע על {topic}",
    "פרטים על {topic}",
    
    # How-to
    "איך לעשות {action}",
    "דרכים ל{action}",
    "כיצד {action}",
    
    # Definitions
    "הגדרה של {term}",
    "משמעות של {term}",
    "מהו {term}",
    
    # Lists
    "רשימת {items}",
    "סוגים של {category}",
    "דוגמאות ל{examples}",
]


def extract_key_phrases(text: str, max_phrases: int = 3) -> List[str]:
    """Extract key phrases from text (simple heuristic)."""
    # Split into sentences
    sentences = text.split('.')
    
    phrases = []
    for sentence in sentences[:max_phrases]:
        sentence = sentence.strip()
        if not sentence:
            continue
        
        # Extract first few words as key phrase
        words = sentence.split()[:5]
        if len(words) >= 3:
            phrase = ' '.join(words)
            phrases.append(phrase)
    
    return phrases


def generate_template_query(passage: str, template_type: str = "random") -> str:
    """Generate a query using templates."""
    # Extract key phrases from passage
    phrases = extract_key_phrases(passage)
    
    if not phrases:
        # Fallback: use first words
        words = passage.split()[:10]
        return f"מידע על {' '.join(words[:3])}"
    
    # Select template
    if template_type == "random":
        template = random.choice(HEBREW_TEMPLATES)
    else:
        template = HEBREW_TEMPLATES[0]
    
    # Fill template
    key_phrase = random.choice(phrases)
    
    # Simple placeholder filling
    if "{topic}" in template:
        query = template.format(topic=key_phrase)
    elif "{action}" in template:
        query = template.format(action=key_phrase)
    elif "{term}" in template:
        query = template.format(term=key_phrase)
    else:
        # Fallback
        query = f"מידע על {key_phrase}"
    
    return query


def generate_queries_for_passage(
    passage: str,
    doc_id: str,
    num_queries: int = 2,
    method: str = "template",
) -> List[Dict]:
    """
    Generate multiple queries for a single passage.
    
    Args:
        passage: The passage text
        doc_id: Document ID
        num_queries: Number of queries to generate
        method: Generation method ('template' or 'llm')
    
    Returns:
        List of query-passage pairs
    """
    pairs = []
    
    for i in range(num_queries):
        if method == "template":
            query = generate_template_query(passage)
        else:
            # TODO: Implement LLM-based generation
            query = generate_template_query(passage)
        
        pair = {
            "query": query,
            "positive": passage,
            "doc_id": f"{doc_id}",
            "query_id": f"{doc_id}_q{i}",
        }
        pairs.append(pair)
    
    return pairs


def generate_llm_query(passage: str, model: str = "gpt-3.5-turbo") -> str:
    """
    Generate query using LLM (optional).
    Requires OpenAI API key or similar.
    """
    try:
        import openai
        
        prompt = f"""בהינתן הפסקה הבאה בעברית, צור שאלה טבעית שמישהו עשוי לשאול שהתשובה לה היא הפסקה הזו.

פסקה:
{passage[:500]}

שאלה בעברית (רק את השאלה, ללא הסבר):"""

        response = openai.ChatCompletion.create(
            model=model,
            messages=[
                {"role": "system", "content": "אתה עוזר ליצירת שאלות בעברית."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            max_tokens=100,
        )
        
        query = response.choices[0].message.content.strip()
        return query
        
    except ImportError:
        logger.warning("OpenAI not installed. Install with: pip install openai")
        return generate_template_query(passage)
    except Exception as e:
        logger.warning(f"LLM generation failed: {e}. Falling back to templates.")
        return generate_template_query(passage)


def load_corpus(corpus_path: Path) -> List[str]:
    """Load corpus from text file."""
    with open(corpus_path, 'r', encoding='utf-8') as f:
        passages = [line.strip() for line in f if line.strip()]
    return passages


def save_pairs(pairs: List[Dict], output_path: Path):
    """Save pairs to JSONL."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        for pair in pairs:
            f.write(json.dumps(pair, ensure_ascii=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description="Generate query-passage pairs")
    parser.add_argument(
        "--corpus",
        type=Path,
        required=True,
        help="Path to corpus.txt",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output path for pairs.jsonl",
    )
    parser.add_argument(
        "--queries-per-passage",
        type=int,
        default=2,
        help="Number of queries to generate per passage (default: 2)",
    )
    parser.add_argument(
        "--method",
        type=str,
        choices=["template", "llm"],
        default="template",
        help="Generation method (default: template)",
    )
    parser.add_argument(
        "--use-llm",
        action="store_true",
        help="Use LLM for query generation",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-3.5-turbo",
        help="LLM model name (default: gpt-3.5-turbo)",
    )
    parser.add_argument(
        "--max-passages",
        type=int,
        default=None,
        help="Maximum passages to process (for testing)",
    )
    
    args = parser.parse_args()
    
    # Load corpus
    logger.info(f"Loading corpus from {args.corpus}...")
    passages = load_corpus(args.corpus)
    logger.info(f"Loaded {len(passages)} passages")
    
    if args.max_passages:
        passages = passages[:args.max_passages]
        logger.info(f"Processing first {len(passages)} passages")
    
    # Generate pairs
    method = "llm" if args.use_llm else args.method
    logger.info(f"Generating {args.queries_per_passage} queries per passage using {method}...")
    
    all_pairs = []
    for idx, passage in enumerate(tqdm(passages, desc="Generating pairs")):
        doc_id = f"doc_{idx:06d}"
        
        pairs = generate_queries_for_passage(
            passage=passage,
            doc_id=doc_id,
            num_queries=args.queries_per_passage,
            method=method,
        )
        
        all_pairs.extend(pairs)
    
    # Save
    logger.info(f"Saving {len(all_pairs)} pairs to {args.out}...")
    save_pairs(all_pairs, args.out)
    
    # Statistics
    logger.info("\n" + "="*60)
    logger.info("Generation Summary")
    logger.info("="*60)
    logger.info(f"Total passages:       {len(passages)}")
    logger.info(f"Total pairs:          {len(all_pairs)}")
    logger.info(f"Queries per passage:  {args.queries_per_passage}")
    logger.info(f"Method:               {method}")
    logger.info(f"\nOutput saved to: {args.out}")
    logger.info("✅ Pair generation completed!")


if __name__ == "__main__":
    main()

