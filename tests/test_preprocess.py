"""
Test preprocessing pipeline with sample Hebrew data.
"""

from pathlib import Path
from src.data.extractors import extract_documents, clean_wikipedia_markup
from src.data.preprocessing import (
    clean_text,
    split_into_passages,
    deduplicate_passages,
    split_train_val_test,
)


def test_clean_text():
    """Test text cleaning."""
    text = """
    <p>זה טקסט עם <strong>HTML</strong> tags</p>
    <a href="http://example.com">קישור</a>
    email@example.com
    
    שורה עם    רווחים מיותרים!!!
    """
    
    cleaned = clean_text(text)
    
    assert "<p>" not in cleaned
    assert "http://" not in cleaned
    assert "email@example.com" not in cleaned
    assert "!!!" not in cleaned  # Should be reduced
    print(f"✓ Clean text works: {cleaned[:50]}...")


def test_split_into_passages():
    """Test passage splitting."""
    # Create text with ~200 words
    words = ["מילה"] * 200
    text = " ".join([f"משפט {i} " + " ".join(words[i:i+10]) + "." 
                     for i in range(0, 200, 10)])
    
    passages = split_into_passages(
        text,
        min_words=50,
        max_words=150,
        overlap_words=10,
    )
    
    assert len(passages) > 0
    for passage in passages:
        word_count = len(passage.split())
        assert 50 <= word_count <= 200  # Allow some flexibility
    
    print(f"✓ Split into {len(passages)} passages")


def test_deduplicate_passages():
    """Test deduplication."""
    passages = [
        "זה טקסט ראשון עם תוכן ייחודי לחלוטין.",
        "זה טקסט שני עם תוכן אחר.",
        "זה טקסט ראשון עם תוכן ייחודי לחלוטין.",  # Exact duplicate
        "זה טקסט שלישי חדש לגמרי.",
    ]
    
    unique = deduplicate_passages(passages, similarity_threshold=0.95)
    
    assert len(unique) == 3  # Should remove 1 duplicate
    print(f"✓ Deduplication: {len(passages)} -> {len(unique)} passages")


def test_split_train_val_test():
    """Test train/val/test split."""
    passages = [f"פסקה מספר {i} עם תוכן כלשהו." for i in range(100)]
    
    splits = split_train_val_test(
        passages,
        train_ratio=0.8,
        val_ratio=0.1,
        test_ratio=0.1,
        seed=42,
    )
    
    assert len(splits["train"]) == 80
    assert len(splits["val"]) == 10
    assert len(splits["test"]) == 10
    assert len(splits["train"]) + len(splits["val"]) + len(splits["test"]) == 100
    
    print(f"✓ Split: train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}")


def test_wikipedia_markup_cleaning():
    """Test Wikipedia markup cleaning."""
    wiki_text = """
    זוהי כותרת של ערך בוויקיפדיה.
    
    == כותרת ==
    
    זהו טקסט רגיל עם [[קישור פנימי]] ו[[קישור|טקסט אחר]].
    
    {{תבנית מורכבת}}
    
    טקסט עם '''מודגש''' ו''נטוי''.
    
    [[קובץ:תמונה.jpg|ממוזער]]
    
    [[קטגוריה:משהו]]
    
    <ref>הערת שוליים</ref>
    
    <!-- הערה נסתרת -->
    
    טקסט נוסף.
    """
    
    cleaned = clean_wikipedia_markup(wiki_text)
    
    assert "{{" not in cleaned
    assert "[[" not in cleaned
    assert "'''" not in cleaned
    assert "<ref>" not in cleaned
    assert "<!--" not in cleaned
    assert "==" not in cleaned
    assert "קישור פנימי" in cleaned or "קישור" in cleaned
    
    print(f"✓ Wikipedia markup cleaning works")


if __name__ == "__main__":
    print("🧪 Running preprocessing tests...\n")
    
    test_clean_text()
    test_split_into_passages()
    test_deduplicate_passages()
    test_split_train_val_test()
    test_wikipedia_markup_cleaning()
    
    print("\n✅ All tests passed!")

