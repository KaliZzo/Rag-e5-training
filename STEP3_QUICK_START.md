# 🚀 שלב 3 - Quick Start

## דרישות מקדימות
- ✅ שלב 1 הושלם (corpus processed)
- ✅ שלב 2 הושלם (pairs.jsonl exists)
- ✅ GPU מומלץ (אבל לא חובה)

## התקנה

```bash
uv sync --extra train
```

## אימון בסיסי (5 דקות על GPU)

```bash
# בדיקה מהירה - 1000 דוגמאות
python scripts/train.py \
    experiment=baseline \
    data.train_pairs=data/processed/train/pairs.jsonl \
    training.epochs=1 \
    training.batch_size=16 \
    training.eval_steps=0 \
    training.output_dir=models/checkpoints/quick_test
```

## אימון מלא

```bash
# אימון רגיל
python scripts/train.py experiment=baseline

# עם FP16 (מהיר פי 2-3)
python scripts/train.py experiment=baseline training.fp16=true

# עם GPU חזק (batch גדול)
python scripts/train.py \
    experiment=baseline \
    training.batch_size=64 \
    training.fp16=true
```

## העברה ל-Production

```bash
python scripts/promote_to_production.py \
    --model-path models/checkpoints/e5_he_baseline \
    --version v1.0.0 \
    --description "Baseline E5-base fine-tuned on Hebrew"
```

## מה לצפות?

**זמני אימון משוערים (2 epochs, 10K pairs):**
- CPU: 2-4 שעות
- GPU (GTX 1080): 30-60 דקות  
- GPU (RTX 3090): 10-20 דקות
- GPU (A100): 5-10 דקות

**תוצאות צפויות:**
- Loss: מתחיל ב-~2-3, צריך לרדת ל-~0.5-1.0
- MRR@10: צפוי 0.7-0.9 (תלוי באיכות הדאטה)

## בעיות נפוצות

**Out of Memory:**
```bash
python scripts/train.py training.batch_size=8
```

**איטי מדי:**
```bash
python scripts/train.py training.fp16=true
```

**Loss לא יורד:**
- בדוק שה-queries ב-pairs.jsonl הגיוניות
- הקטן learning rate: `training.learning_rate=1e-5`

## מדריך מלא

ראה [STEP3_GUIDE.md](STEP3_GUIDE.md) לפרטים מלאים.
