##  שלב 3 - Fine-tuning מודל Embedding

## 📋 סקירה

שלב זה מאמן (fine-tunes) מודל embedding על זוגות query-passage עבריים.

**דרישות מקדימות:**
- ✅ שלב 1 הושלם: יש corpus מעובד
- ✅ שלב 2 הושלם: יש `pairs.jsonl`

## 🎯 מה המודל לומד?

המודל לומד ל**קרב** (bring closer) embeddings של:
- Query ↔ Positive passage (התשובה הנכונה)

ול**הרחיק** (push away) embeddings של:
- Query ↔ Negative passages (תשובות שגויות)

**Loss Function:** MultipleNegativesRankingLoss
- משתמש ב-in-batch negatives
- אפשר להוסיף hard negatives מ-BM25

---

## 🚀 התקנה

```bash
cd /Users/nisim/Desktop/Embedding-Rag

# התקן dependencies
uv sync --extra train

# או
pip install -r requirements/train.txt
```

---

## 📝 קונפיגורציה

### אופציה 1: עריכת Config קיים

ערוך `configs/experiment/baseline.yaml`:

```yaml
# Model
model:
  name: intfloat/multilingual-e5-base  # או e5-large
  max_seq_length: 512

# Data
data:
  train_pairs: data/processed/train/pairs.jsonl
  val_pairs: data/processed/val/pairs.jsonl

# Training
training:
  epochs: 2
  learning_rate: 2e-5
  batch_size: 32
  warmup_steps: 500
  output_dir: models/checkpoints/e5_he_baseline
  fp16: true
```

### אופציה 2: Override דרך CLI

```bash
python scripts/train.py \
    experiment=baseline \
    training.epochs=3 \
    training.batch_size=64
```

---

## 🏃 אימון

### אימון בסיסי

```bash
# עם default config
python scripts/train.py

# עם experiment ספציפי
python scripts/train.py experiment=baseline

# Override פרמטרים
python scripts/train.py \
    experiment=baseline \
    training.epochs=3 \
    training.batch_size=64 \
    training.learning_rate=1e-5
```

### אימון עם Hard Negatives

```bash
# ודא שיש לך train_bm25.jsonl מ-שלב 2
python scripts/train.py \
    experiment=baseline \
    data.train_pairs=data/interim/negative_mining/train_bm25.jsonl \
    training.use_hard_negatives=true
```

### פרמטרים חשובים

| פרמטר | ברירת מחדל | תיאור |
|-------|------------|-------|
| `training.epochs` | 1 | מספר epochs |
| `training.batch_size` | 32 | גודל batch |
| `training.learning_rate` | 2e-5 | learning rate |
| `training.warmup_steps` | 500 | warmup steps |
| `training.fp16` | false | mixed precision (מהיר יותר) |
| `training.eval_steps` | 500 | כל כמה steps להעריך |
| `training.save_steps` | 1000 | כל כמה steps לשמור checkpoint |

---

## 📊 מה קורה באימון?

```
Epoch 1/2:   
  Step 100: loss=2.345
  Step 200: loss=1.876
  Step 500: Evaluation - MRR@10: 0.756
  Step 500: Saving checkpoint...
  Step 1000: loss=1.234
  Step 1000: Saving checkpoint...
  
Epoch 2/2:
  Step 1100: loss=1.102
  Step 1500: Evaluation - MRR@10: 0.823
  ...
  
Training completed!
Model saved to: models/checkpoints/e5_he_baseline
```

**Metrics:**
- **Loss** - צריך לרדת
- **MRR@10** (Mean Reciprocal Rank) - צריך לעלות
  - 0.5 = ממוצע, המסמך הנכון במקום 2
  - 0.8 = טוב, המסמך הנכון בדרך כלל ראשון
  - 1.0 = מושלם (לא ריאלי)

---

## 💾 תוצרים

אחרי אימון, יווצרו:

```
models/checkpoints/e5_he_baseline/
├── config.json                 # Model config
├── pytorch_model.bin           # Model weights
├── tokenizer_config.json       # Tokenizer config
├── training_config.json        # Training hyperparameters
├── modules.json                # SentenceTransformer modules
└── eval/                       # Evaluation results (if provided val data)
    └── Information-Retrieval_evaluation_val_results.csv
```

---

## 🎓 העברה ל-Production

אחרי אימון מוצלח, העתק למודל לייצור:

```bash
python scripts/promote_to_production.py \
    --model-path models/checkpoints/e5_he_baseline \
    --version v1.0.0 \
    --description "Baseline E5-base fine-tuned on Hebrew OSCAR"
```

זה יוצר:

```
models/production/
├── v1.0.0/
│   ├── model/              # העתק מלא של המודל
│   └── metadata.json       # מטא-דאטה
├── latest -> v1.0.0        # symlink לגרסה אחרונה
└── registry.json           # רשימת כל הגרסאות
```

---

## 🔧 טיפים ואופטימיזציה

### 1. GPU vs CPU

```bash
# בדוק אם יש GPU
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"

# אם יש GPU - השתמש ב-FP16 (מהיר פי 2-3)
python scripts/train.py training.fp16=true
```

### 2. Batch Size

- **GPU קטן (8GB):** `batch_size=16-32`
- **GPU בינוני (16GB):** `batch_size=32-64`
- **GPU גדול (24GB+):** `batch_size=64-128`

אם יש **Out of Memory**:
```bash
# הקטן batch size
python scripts/train.py training.batch_size=16

# או השתמש ב-gradient accumulation (TODO)
```

### 3. Learning Rate

- **E5-base:** `2e-5` (ברירת מחדל)
- **E5-large:** `1e-5` (נמוך יותר למודל גדול)
- **מקרפיש:** `5e-6` (נמוך מאוד אם fine-tuning על מודל שכבר fine-tuned)

### 4. Epochs

- **דאטה גדול (>100K pairs):** 1-2 epochs
- **דאטה בינוני (10K-100K):** 2-3 epochs
- **דאטה קטן (<10K):** 3-5 epochs

**אזהרה:** יותר מדי epochs → overfitting!

### 5. Hard Negatives

Hard negatives משפרים ביצועים אבל:
- **איטי יותר** (batch size קטן יותר)
- **דורש יותר זיכרון**

התחל בלי hard negatives, הוסף אם צריך שיפור.

---

## 📈 מעקב באימון (MLflow)

```bash
# התחל MLflow server (terminal נפרד)
mlflow ui --backend-store-uri experiments/mlruns

# פתח דפדפן: http://localhost:5000
```

ב-MLflow תראה:
- Loss curves
- Evaluation metrics
- Hyperparameters
- Artifacts (saved models)

---

## 🧪 בדיקה מהירה (לפני אימון מלא)

```bash
# אמן על 1000 דוגמאות ראשונות, 1 epoch
python -c "
from pathlib import Path
from src.utils.io import load_jsonl, save_jsonl

# טען ושמור רק 1000 ראשונות
pairs = load_jsonl(Path('data/processed/train/pairs.jsonl'))[:1000]
save_jsonl(Path('data/processed/train/pairs_sample.jsonl'), pairs)
print(f'✅ Created sample with {len(pairs)} pairs')
"

# אמן על הדגימה
python scripts/train.py \
    experiment=baseline \
    data.train_pairs=data/processed/train/pairs_sample.jsonl \
    training.epochs=1 \
    training.batch_size=16 \
    training.output_dir=models/checkpoints/test_run
```

**זמן צפוי:**
- CPU: ~30-60 דקות
- GPU: ~5-10 דקות

---

## ❌ פתרון בעיות

### Out of Memory (OOM)

```bash
# פתרון 1: הקטן batch size
python scripts/train.py training.batch_size=8

# פתרון 2: הקטן max_seq_length
python scripts/train.py model.max_seq_length=256

# פתרון 3: השתמש במודל קטן יותר
python scripts/train.py model.name=intfloat/multilingual-e5-small
```

### Loss לא יורד

1. **Learning rate גבוה מדי** → הקטן ל-`1e-5`
2. **דאטה לא טוב** → בדוק `pairs.jsonl`, וודא שהשאילתות הגיוניות
3. **Model לא נטען** → בדוק שיש אינטרנט להורדת המודל הראשונה

### "No module named 'sentence_transformers'"

```bash
pip install sentence-transformers>=3.0
# או
uv sync --extra train
```

### Validation MRR לא משתפר

- **Overfitting** → עצור מוקדם, השתמש ב-fewer epochs
- **Val data לא טוב** → בדוק `val/pairs.jsonl`
- **Model לא מתאים** → נסה E5-large

---

## 📊 השוואת מודלים

| Model | Size | Speed | Quality | Recommended For |
|-------|------|-------|---------|-----------------|
| `multilingual-e5-small` | 118M | מהיר מאוד | בסיסי | POC, testing |
| `multilingual-e5-base` | 278M | מהיר | טוב | **Production (recommended)** |
| `multilingual-e5-large` | 560M | בינוני | מצוין | High-quality, אם יש GPU |
| `multilingual-e5-large-instruct` | 560M | בינוני | מצוין+ | **Best quality** |

---

## ✅ סיכום - צ'קליסט

- [ ] יש `pairs.jsonl` מ-שלב 2
- [ ] `sentence-transformers` מותקן
- [ ] Config ערוך או override מוכן
- [ ] GPU זמין (אופציונלי אך מומלץ)
- [ ] `python scripts/train.py` רץ בהצלחה
- [ ] Loss יורד
- [ ] Model נשמר ב-`models/checkpoints/`
- [ ] (אופציונלי) הועבר ל-production

**אם כל הצ'קליסט עבר ✅ → שלב 3 הושלם!**

**הבא: שלב 4 - הערכה (Evaluation)** 🎯

---

## 📚 משאבים נוספים

- [SentenceTransformers Docs](https://www.sbert.net/)
- [E5 Paper](https://arxiv.org/abs/2212.03533)
- [Training Tips](https://www.sbert.net/docs/training/overview.html)

