#!/usr/bin/env python3
"""
Test the preprocessing pipeline with sample data.
Creates sample files and runs the full pipeline.

Usage:
    python scripts/test_pipeline.py
"""

import logging
from pathlib import Path
import json
import sys

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.extractors import extract_documents
from src.data.preprocessing import (
    clean_text,
    split_into_passages,
    deduplicate_passages,
    split_train_val_test,
)
from src.utils.io import save_text, save_json

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


SAMPLE_HEBREW_TEXT = """
ישראל, באופן רשמי מדינת ישראל, היא מדינה ריבונית במזרח התיכון. 
היא ממוקמת על החוף המזרחי של הים התיכון, ומגבילה עם לבנון בצפון, 
סוריה בצפון-מזרח, ירדן במזרח, הרשות הפלסטינית ומצרים בדרום-מזרח. 

ישראל הוכרזה ב-14 במאי 1948, עם סיום המנדט הבריטי על פלשתינה (א"י). 
המדינה מוגדרת כמדינה יהודית ודמוקרטית, והיא הבית הלאומי היחיד של העם היהודי. 
ירושלים היא הבירה המוכרזת והמושב של ממשלת ישראל, אך הקהילה הבינלאומית אינה מכירה בזאת.

כלכלת ישראל היא כלכלה מפותחת ומגוונת. המדינה מובילה בתחום ההיי-טק, 
והיא נחשבת ל"אומת הסטארט-אפ" בשל מספר החברות הסטארט-אפ הרב לנפש. 
התוצר המקומי הגולמי של ישראל עומד על כ-400 מיליארד דולר.

תרבות ישראל משלבת אלמנטים יהודיים, ערביים ומערביים. העברית והערבית הן 
השפות הרשמיות, והמדינה ידועה בסצנת התרבות והאמנות התוססת שלה. 
החינוך בישראל הוא חובה ונחשב לאחד המתקדמים בעולם.

המדינה מתמודדת עם אתגרים רבים, כולל סכסוך ישראלי-פלסטיני מתמשך, 
איומי ביטחון אזוריים, ופערים חברתיים וכלכליים פנימיים. 
למרות זאת, ישראל ממשיכה להתפתח ולצמוח בתחומים רבים.

"""


def create_sample_data():
    """Create sample data files for testing."""
    logger.info("Creating sample data files...")
    
    test_dir = Path("data/raw/docs/test")
    test_dir.mkdir(parents=True, exist_ok=True)
    
    # Create TXT file
    txt_path = test_dir / "sample_hebrew.txt"
    txt_path.write_text(SAMPLE_HEBREW_TEXT * 10, encoding="utf-8")  # Repeat 10 times
    logger.info(f"✓ Created {txt_path}")
    
    # Create JSONL file (OSCAR format)
    jsonl_path = test_dir / "sample_oscar.jsonl"
    docs = []
    for i in range(5):
        docs.append({
            "text": SAMPLE_HEBREW_TEXT + f" מסמך מספר {i}.",
            "id": f"doc_{i}",
        })
    
    with open(jsonl_path, 'w', encoding='utf-8') as f:
        for doc in docs:
            f.write(json.dumps(doc, ensure_ascii=False) + '\n')
    logger.info(f"✓ Created {jsonl_path}")
    
    # Create HTML file
    html_path = test_dir / "sample_page.html"
    html_content = f"""
    <!DOCTYPE html>
    <html lang="he" dir="rtl">
    <head>
        <title>דף לדוגמה</title>
        <style>body {{ font-family: Arial; }}</style>
    </head>
    <body>
        <h1>כותרת ראשית</h1>
        <p>{SAMPLE_HEBREW_TEXT}</p>
        <script>console.log("test");</script>
    </body>
    </html>
    """
    html_path.write_text(html_content, encoding="utf-8")
    logger.info(f"✓ Created {html_path}")
    
    return test_dir


def test_full_pipeline():
    """Run the full preprocessing pipeline."""
    logger.info("\n" + "="*60)
    logger.info("🧪 Testing Full Preprocessing Pipeline")
    logger.info("="*60 + "\n")
    
    # Create sample data
    test_dir = create_sample_data()
    
    # Setup output dirs
    interim_dir = Path("data/interim/test")
    processed_dir = Path("data/processed/test_run")
    interim_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    
    # Step 1: Extract
    logger.info("\n📄 Step 1: Extracting documents...")
    documents = extract_documents(
        test_dir,
        output_dir=interim_dir / "extracted",
        formats=["txt", "html", "json", "jsonl"],
    )
    logger.info(f"✓ Extracted {len(documents)} documents")
    
    if len(documents) == 0:
        logger.error("❌ No documents extracted!")
        return False
    
    # Step 2: Clean
    logger.info("\n🧹 Step 2: Cleaning texts...")
    cleaned_docs = []
    for doc in documents:
        cleaned = clean_text(doc["text"])
        if cleaned:
            cleaned_docs.append(cleaned)
    logger.info(f"✓ Cleaned {len(cleaned_docs)} documents")
    
    # Step 3: Split into passages
    logger.info("\n✂️  Step 3: Splitting into passages...")
    all_passages = []
    for doc in cleaned_docs:
        passages = split_into_passages(
            doc,
            min_words=50,
            max_words=200,
            overlap_words=10,
        )
        all_passages.extend(passages)
    logger.info(f"✓ Created {len(all_passages)} passages")
    
    if len(all_passages) == 0:
        logger.error("❌ No passages created!")
        return False
    
    # Step 4: Deduplicate
    logger.info("\n🔄 Step 4: Deduplicating...")
    unique_passages = deduplicate_passages(all_passages, similarity_threshold=0.95)
    logger.info(f"✓ After deduplication: {len(unique_passages)} passages")
    
    # Step 5: Split train/val/test
    logger.info("\n📊 Step 5: Splitting train/val/test...")
    splits = split_train_val_test(
        unique_passages,
        train_ratio=0.8,
        val_ratio=0.1,
        test_ratio=0.1,
        seed=42,
    )
    
    # Step 6: Save
    logger.info("\n💾 Step 6: Saving to disk...")
    for split_name, passages in splits.items():
        split_dir = processed_dir / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        
        corpus_path = split_dir / "corpus.txt"
        save_text(corpus_path, passages)
        logger.info(f"✓ Saved {split_name}: {len(passages)} passages")
    
    # Compute statistics
    train_passages = splits["train"]
    word_counts = [len(p.split()) for p in train_passages]
    stats = {
        "num_passages": len(train_passages),
        "total_words": sum(word_counts),
        "avg_words": sum(word_counts) / len(train_passages),
        "min_words": min(word_counts),
        "max_words": max(word_counts),
    }
    save_json(processed_dir / "train" / "stats.json", stats)
    
    # Print summary
    logger.info("\n" + "="*60)
    logger.info("📈 Pipeline Summary")
    logger.info("="*60)
    logger.info(f"Documents extracted:    {len(documents)}")
    logger.info(f"Documents cleaned:      {len(cleaned_docs)}")
    logger.info(f"Passages created:       {len(all_passages)}")
    logger.info(f"After deduplication:    {len(unique_passages)}")
    logger.info(f"Train passages:         {len(splits['train'])}")
    logger.info(f"Val passages:           {len(splits['val'])}")
    logger.info(f"Test passages:          {len(splits['test'])}")
    logger.info(f"\nAverage words/passage:  {stats['avg_words']:.1f}")
    logger.info(f"Word range:             {stats['min_words']}-{stats['max_words']}")
    logger.info("\n✅ Pipeline test completed successfully!")
    logger.info(f"\n📁 Output saved to: {processed_dir}")
    
    return True


if __name__ == "__main__":
    success = test_full_pipeline()
    sys.exit(0 if success else 1)

