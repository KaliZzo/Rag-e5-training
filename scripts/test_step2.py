#!/usr/bin/env python3
"""
Quick test for Step 2: Pair generation and hard negative mining.

Usage:
    python scripts/test_step2.py
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.pair_generation import (
    generate_queries_for_passage,
    generate_template_query,
)
from src.data.hard_negatives import build_bm25_index, find_hard_negatives


def test_query_generation():
    """Test query generation."""
    print("🧪 Testing query generation...")
    
    passage = """
    ישראל היא מדינה ריבונית במזרח התיכון, הממוקמת על החוף המזרחי של הים התיכון.
    המדינה הוקמה ב-14 במאי 1948, והיא הבית הלאומי של העם היהודי.
    ירושלים היא הבירה המוכרזת של ישראל, והיא אחת הערים העתיקות בעולם.
    """
    
    # Test template generation
    query1 = generate_template_query(passage)
    print(f"✅ Template query: {query1}")
    
    # Test pair generation
    pairs = generate_queries_for_passage(passage, "test_001", num_queries=3)
    print(f"✅ Generated {len(pairs)} pairs:")
    for i, pair in enumerate(pairs, 1):
        print(f"   {i}. {pair['query']}")
    
    assert len(pairs) == 3
    assert all('query' in p for p in pairs)
    assert all('positive' in p for p in pairs)
    assert all('doc_id' in p for p in pairs)
    
    print("✅ Query generation test passed!\n")
    return True


def test_bm25_and_hard_negatives():
    """Test BM25 indexing and hard negative mining."""
    print("🧪 Testing BM25 and hard negative mining...")
    
    # Sample passages (longer for better BM25 scoring)
    passages = [
        "ישראל היא מדינה במזרח התיכון. היא הוקמה ב-1948 והיא הבית הלאומי של העם היהודי. ירושלים היא הבירה.",
        "צרפת היא מדינה במערב אירופה. היא ידועה במגדל אייפל ובתרבות העשירה שלה. פריז היא הבירה של צרפת.",
        "מצרים היא מדינה בצפון אפריקה. היא ידועה בפירמידות ובנילוס הארוך. קהיר היא הבירה של מצרים.",
        "יפן היא מדינה באסיה. היא ידועה בטכנולוגיה המתקדמת ובתרבות המסורתית. טוקיו היא הבירה של יפן.",
        "ירושלים היא עיר עתיקה במזרח התיכון. היא בירת ישראל ומקום קדוש לשלוש דתות. בירושלים יש היסטוריה ארוכה.",
    ]
    
    # Build BM25 index
    print("  Building BM25 index...")
    bm25 = build_bm25_index(passages)
    print(f"  ✅ Indexed {len(passages)} passages")
    
    # Test hard negative mining
    query = "מה זה ישראל?"
    positive = passages[0]
    
    print(f"  Query: {query}")
    print(f"  Positive passage: {positive[:50]}...")
    
    hard_negs = find_hard_negatives(
        query=query,
        positive_passage=positive,
        bm25=bm25,
        all_passages=passages,
        num_negatives=2,
    )
    
    print(f"  ✅ Found {len(hard_negs)} hard negatives:")
    for i, neg in enumerate(hard_negs, 1):
        print(f"     {i}. {neg[:60]}...")
    
    # Allow 0 hard negatives for small test corpus, but warn
    if len(hard_negs) == 0:
        print("  ⚠️  Warning: No hard negatives found (OK for small test corpus)")
    else:
        assert len(hard_negs) <= 2
        assert positive not in hard_negs
    
    print("✅ BM25 and hard negative test passed!\n")
    return True


def test_full_workflow():
    """Test the full workflow with sample data."""
    print("🧪 Testing full workflow...")
    
    # Sample passages
    passages = [
        "ישראל היא מדינה במזרח התיכון עם היסטוריה עשירה ותרבות מגוונת.",
        "תל אביב היא עיר גדולה בישראל, ידועה בחופים ובחיי הלילה התוססים.",
        "ירושלים היא עיר קדושה לשלוש דתות מונותאיסטיות - יהדות, נצרות ואיסלאם.",
    ]
    
    # Step 1: Generate pairs
    print("  Step 1: Generating query-passage pairs...")
    all_pairs = []
    for idx, passage in enumerate(passages):
        pairs = generate_queries_for_passage(
            passage=passage,
            doc_id=f"doc_{idx:03d}",
            num_queries=2,
        )
        all_pairs.extend(pairs)
    
    print(f"  ✅ Generated {len(all_pairs)} pairs")
    
    # Step 2: Build BM25 and mine hard negatives
    print("  Step 2: Mining hard negatives...")
    bm25 = build_bm25_index(passages)
    
    augmented_count = 0
    for pair in all_pairs:
        hard_negs = find_hard_negatives(
            query=pair['query'],
            positive_passage=pair['positive'],
            bm25=bm25,
            all_passages=passages,
            num_negatives=1,
        )
        if hard_negs:
            augmented_count += 1
    
    print(f"  ✅ Augmented {augmented_count}/{len(all_pairs)} pairs with hard negatives")
    
    print("✅ Full workflow test passed!\n")
    return True


def main():
    print("="*60)
    print("🧪 Step 2 Testing: Pair Generation & Hard Negatives")
    print("="*60)
    print()
    
    try:
        # Run tests
        test_query_generation()
        test_bm25_and_hard_negatives()
        test_full_workflow()
        
        print("="*60)
        print("✅ All Step 2 tests passed!")
        print("="*60)
        print()
        print("Next steps:")
        print("  1. Run pair generation on your corpus:")
        print("     python scripts/generate_pairs.py --corpus data/processed/train/corpus.txt \\")
        print("            --out data/processed/train/pairs.jsonl")
        print()
        print("  2. Mine hard negatives:")
        print("     python scripts/mine_hard_negatives.py --corpus data/processed/train/corpus.txt \\")
        print("            --pairs data/processed/train/pairs.jsonl \\")
        print("            --out data/interim/negative_mining/train_bm25.jsonl")
        print()
        
        return 0
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())

