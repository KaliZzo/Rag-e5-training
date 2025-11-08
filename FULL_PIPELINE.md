# 🚀 Pipeline מלא - מתחילת ועד סוף

## תזרים מלא (End-to-End)

```
Raw Data → Preprocessing → Pairs → Training → Evaluation → Index → API
```

---

## 📝 השלבים

### שלב 0: Setup

```bash
cd /Users/nisim/Desktop/Embedding-Rag

# התקן dependencies
uv sync --extra dev --extra train --extra serve

# או
pip install -e ".[dev,train,serve]"
```

---

### שלב 1: הורדת דאטה + Preprocessing

```bash
# 1.1 הורד OSCAR Hebrew (1000 מסמכים לדוגמה)
uv run python scripts/download_oscar.py \
    --output data/raw/docs/oscar_hebrew.jsonl \
    --max-samples 1000

# 1.2 עבד את הדאטה
uv run python scripts/preprocess_data.py

# 1.3 בדוק תוצאות
wc -l data/processed/train/corpus.txt
cat data/processed/train/stats.json
```

**פלט:** `data/processed/{train,val,test}/corpus.txt`

---

### שלב 2: יצירת Pairs + Hard Negatives

```bash
# 2.1 יצור query-passage pairs
uv run python scripts/generate_pairs.py \
    --corpus data/processed/train/corpus.txt \
    --out data/processed/train/pairs.jsonl \
    --queries-per-passage 2

# 2.2 כרה hard negatives (אופציונלי)
uv run python scripts/mine_hard_negatives.py \
    --corpus data/processed/train/corpus.txt \
    --pairs data/processed/train/pairs.jsonl \
    --out data/interim/negative_mining/train_bm25.jsonl

# 2.3 בדוק
wc -l data/processed/train/pairs.jsonl
head -1 data/processed/train/pairs.jsonl | python -m json.tool
```

**פלט:** `data/processed/train/pairs.jsonl`

---

### שלב 3: אימון המודל

```bash
# 3.1 אמן
uv run python scripts/train.py \
    training.epochs=2 \
    training.batch_size=32 \
    training.fp16=true

# 3.2 העבר ל-production
uv run python scripts/promote_to_production.py \
    --model-path models/checkpoints/e5_he_baseline \
    --version v1.0.0 \
    --description "E5-base fine-tuned on Hebrew OSCAR"
```

**פלט:** `models/production/v1.0.0/model/`

---

### שלב 4: הערכה + Index + Serving

```bash
# 4.1 הערך את המודל
uv run python scripts/evaluate.py \
    --model-dir models/production/v1.0.0/model \
    --test-pairs data/processed/test/pairs.jsonl \
    --output models/production/v1.0.0/metrics.json

# 4.2 בנה FAISS index
uv run python scripts/build_index.py \
    --model-dir models/production/v1.0.0/model \
    --corpus data/processed/train/corpus.txt \
              data/processed/val/corpus.txt \
    --output models/production/v1.0.0/index

# 4.3 הפעל API
MODEL_PATH=models/production/v1.0.0/model \
INDEX_PATH=models/production/v1.0.0/index \
uv run python scripts/serve.py

# 4.4 בדוק (terminal אחר)
uv run python scripts/test_api.py
```

**פלט:** API רץ על `http://localhost:8000`

---

## ⏱️ זמנים משוערים

| שלב | CPU | GPU |
|-----|-----|-----|
| 1. Preprocessing (1000 docs) | 1-2 דקות | 1-2 דקות |
| 2. Pair generation (1000 passages) | 1-2 דקות | 1-2 דקות |
| 3. Training (2000 pairs, 2 epochs) | 2-4 שעות | 10-30 דקות |
| 4. Evaluation | 5-10 דקות | 1-2 דקות |
| 4. Index building | 5-10 דקות | 1-2 דקות |

**סה"כ על CPU:** ~3-5 שעות  
**סה"כ על GPU:** ~15-40 דקות

---

## 🎯 Quick Start - כל השלבים ביחד

```bash
#!/bin/bash
cd /Users/nisim/Desktop/Embedding-Rag

# Setup
uv sync --extra dev --extra train --extra serve

# שלב 1: דאטה
uv run python scripts/download_oscar.py --max-samples 1000
uv run python scripts/preprocess_data.py

# שלב 2: Pairs
uv run python scripts/generate_pairs.py \
    --corpus data/processed/train/corpus.txt \
    --out data/processed/train/pairs.jsonl \
    --queries-per-passage 2

# שלב 3: אימון
uv run python scripts/train.py training.epochs=1 training.batch_size=16

# שלב 4: Production
uv run python scripts/promote_to_production.py \
    --model-path models/checkpoints/e5_he_baseline \
    --version v1.0.0

uv run python scripts/evaluate.py \
    --model-dir models/production/v1.0.0/model \
    --test-pairs data/processed/test/pairs.jsonl

uv run python scripts/build_index.py \
    --model-dir models/production/v1.0.0/model \
    --corpus data/processed/train/corpus.txt \
    --output models/production/v1.0.0/index

# Start server
MODEL_PATH=models/production/v1.0.0/model \
INDEX_PATH=models/production/v1.0.0/index \
uv run python scripts/serve.py
```

---

## 🐳 Docker - Pipeline מלא

```bash
# Build
docker-compose build

# Run training
docker-compose up train

# Run serving
docker-compose up serve

# Test API
curl http://localhost:8000/health
```

---

## 📚 מדריכים מפורטים

- [שלב 1: Preprocessing](TESTING.md)
- [שלב 2: Pair Generation](STEP2_GUIDE.md)
- [שלב 3: Training](STEP3_GUIDE.md)
- [שלב 4: Evaluation & Serving](STEP4_GUIDE.md)

---

## ✅ Checklist - Pipeline מלא

- [ ] **שלב 0:** Dependencies מותקנים
- [ ] **שלב 1:** יש corpus ב-`data/processed/train/corpus.txt`
- [ ] **שלב 2:** יש pairs ב-`data/processed/train/pairs.jsonl`
- [ ] **שלב 3:** מודל מאומן ב-`models/checkpoints/`
- [ ] **שלב 4:** מודל ב-production + metrics.json
- [ ] **שלב 4:** Index נבנה ב-`models/production/v1.0.0/index/`
- [ ] **שלב 4:** API server עובד על port 8000

**אם הכל עבר ✅ → הפרויקט מוכן לייצור! 🎉**

---

## 🆘 תמיכה

אם יש בעיות בשלב מסוים:
1. בדוק את המדריך של השלב הספציפי
2. הרץ `bash test_step{N}_quick.sh` (N = 2,3,4)
3. בדוק logs ב-`logs/` directory

---

## 🔄 עדכון מודל

לאחר שינויים בדאטה:

```bash
# הרץ רק את השלבים הרלוונטיים
uv run python scripts/preprocess_data.py    # אם raw data השתנה
uv run python scripts/generate_pairs.py ... # אם corpus השתנה
uv run python scripts/train.py ...          # אימון מחדש
uv run python scripts/build_index.py ...    # index מחדש
```

לא צריך להריץ הכל מחדש! 💡

