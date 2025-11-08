# שלב 2 - יצירת זוגות (Query, Positive) + Hard Negatives

## 📋 סקירה

שלב זה יוצר זוגות של שאילתות ופסקאות עבור אימון המודל:
1. **יצירת זוגות** - מייצר 1-3 שאילתות עבריות לכל פסקה
2. **Hard Negatives** - מוצא פסקאות דומות אך לא רלוונטיות (BM25)

## 🚀 התקנה

```bash
cd /Users/nisim/Desktop/Embedding-Rag

# התקן dependencies נוספים
uv sync

# או
pip install rank-bm25 tqdm
```

## 📝 שלב 2.1: יצירת זוגות (Query-Passage Pairs)

### שימוש בסיסי

```bash
# יצירת זוגות עם תבניות (מהיר, ללא LLM)
python scripts/generate_pairs.py \
    --corpus data/processed/train/corpus.txt \
    --out data/processed/train/pairs.jsonl \
    --queries-per-passage 2
```

### פרמטרים

- `--corpus` - נתיב ל-corpus.txt
- `--out` - נתיב פלט ל-pairs.jsonl
- `--queries-per-passage` - מספר שאילתות לפסקה (ברירת מחדל: 2)
- `--method` - `template` או `llm` (ברירת מחדל: template)
- `--max-passages` - מקסימום פסקאות (לבדיקות)

### שימוש מתקדם - עם LLM (אופציונלי)

```bash
# דורש OPENAI_API_KEY
export OPENAI_API_KEY="your-api-key"

python scripts/generate_pairs.py \
    --corpus data/processed/train/corpus.txt \
    --out data/processed/train/pairs.jsonl \
    --use-llm \
    --model gpt-3.5-turbo \
    --queries-per-passage 3
```

### פורמט הפלט (pairs.jsonl)

```json
{"query": "מה זה ישראל?", "positive": "ישראל היא מדינה...", "doc_id": "doc_000001", "query_id": "doc_000001_q0"}
{"query": "מידע על ישראל", "positive": "ישראל היא מדינה...", "doc_id": "doc_000001", "query_id": "doc_000001_q1"}
```

### בדיקה מהירה

```bash
# יצירת זוגות ל-100 פסקאות ראשונות
python scripts/generate_pairs.py \
    --corpus data/processed/train/corpus.txt \
    --out data/processed/train/pairs_sample.jsonl \
    --queries-per-passage 2 \
    --max-passages 100

# בדוק תוצאות
wc -l data/processed/train/pairs_sample.jsonl
head -2 data/processed/train/pairs_sample.jsonl | python -m json.tool
```

---

## 🎯 שלב 2.2: Hard Negative Mining

### שימוש בסיסי

```bash
python scripts/mine_hard_negatives.py \
    --corpus data/processed/train/corpus.txt \
    --pairs data/processed/train/pairs.jsonl \
    --out data/interim/negative_mining/train_bm25.jsonl \
    --num-negatives 2
```

### פרמטרים

- `--corpus` - נתיב ל-corpus.txt
- `--pairs` - נתיב ל-pairs.jsonl
- `--out` - נתיב פלט לזוגות מורחבים
- `--num-negatives` - מספר hard negatives לכל query (ברירת מחדל: 2)
- `--num-candidates` - מספר מועמדים BM25 לבדיקה (ברירת מחדל: 20)

### פורמט הפלט (train_bm25.jsonl)

```json
{
  "query": "מה זה ישראל?",
  "positive": "ישראל היא מדינה...",
  "doc_id": "doc_000001",
  "query_id": "doc_000001_q0",
  "hard_negatives": [
    "פסקה דומה אך לא רלוונטית 1...",
    "פסקה דומה אך לא רלוונטית 2..."
  ],
  "num_hard_negatives": 2
}
```

### בדיקה מהירה

```bash
# בדוק את הקובץ
wc -l data/interim/negative_mining/train_bm25.jsonl

# הצג דוגמה
head -1 data/interim/negative_mining/train_bm25.jsonl | python -m json.tool
```

---

## 🔄 Pipeline מלא - שלב 2

```bash
# 1. יצירת זוגות
python scripts/generate_pairs.py \
    --corpus data/processed/train/corpus.txt \
    --out data/processed/train/pairs.jsonl \
    --queries-per-passage 2

# 2. Hard negative mining
python scripts/mine_hard_negatives.py \
    --corpus data/processed/train/corpus.txt \
    --pairs data/processed/train/pairs.jsonl \
    --out data/interim/negative_mining/train_bm25.jsonl \
    --num-negatives 2

# 3. בדוק תוצאות
echo "Pairs created:"
wc -l data/processed/train/pairs.jsonl

echo -e "\nWith hard negatives:"
wc -l data/interim/negative_mining/train_bm25.jsonl

echo -e "\nSample pair:"
head -1 data/processed/train/pairs.jsonl | python -m json.tool
```

---

## 📊 מה לצפות

### יצירת זוגות

אם יש לך **1000 פסקאות** ו-**2 queries per passage**:
- ✅ צפו ל-**~2000 זוגות** ב-`pairs.jsonl`
- ✅ כל שאילתה צריכה להיות **שאלה טבעית בעברית**
- ✅ הפסקה (`positive`) צריכה להיות התשובה

### Hard Negatives

אם יש לך **2000 זוגות** ו-**2 negatives per query**:
- ✅ צפו ל-**~2000 זוגות מורחבים**
- ✅ כל זוג יכיל **2 hard negatives**
- ✅ Hard negatives הם פסקאות **דומות אך לא נכונות**

---

## 🧪 בדיקות

### בדיקה אוטומטית

```bash
# רוץ בדיקות על דאטה לדוגמה
python -c "
from pathlib import Path
from src.data.pair_generation import generate_queries_for_passage

passage = 'ישראל היא מדינה במזרח התיכון. היא הוקמה ב-1948.'
pairs = generate_queries_for_passage(passage, 'test_001', num_queries=2)

print('✅ Generated pairs:')
for pair in pairs:
    print(f\"  Query: {pair['query']}\")
print(f'\nTotal: {len(pairs)} pairs')
"
```

### בדיקת BM25

```bash
python -c "
from src.data.hard_negatives import build_bm25_index

passages = [
    'ישראל היא מדינה במזרח התיכון',
    'צרפת היא מדינה במערב אירופה',
    'מצרים היא מדינה בצפון אפריקה'
]

bm25 = build_bm25_index(passages)
print('✅ BM25 index built successfully')
print(f'   Indexed {len(passages)} passages')
"
```

---

## ⚡ טיפים

### 1. התחל קטן
```bash
# בדוק על 100 פסקאות ראשונות
python scripts/generate_pairs.py \
    --corpus data/processed/train/corpus.txt \
    --out data/processed/train/pairs_test.jsonl \
    --max-passages 100 \
    --queries-per-passage 1
```

### 2. שפר שאילתות
אם השאילתות לא טובות מספיק:
- **ערוך תבניות** ב-`src/data/pair_generation.py` (משתנה `HEBREW_TEMPLATES`)
- **השתמש ב-LLM** (GPT-3.5/4) לשאילתות יותר טבעיות
- **הוסף תבניות ספציפיות** לדומיין שלך

### 3. קבע כמות Hard Negatives
- **2 negatives**: טוב להתחלה, מהיר
- **5-7 negatives**: טוב יותר לביצועים, אך איטי יותר
- **1 negative**: אם הדאטה קטן או רוצה אימון מהיר

### 4. חסוך זמן
```bash
# יצירת זוגות + hard negatives ביחד
python scripts/generate_pairs.py \
    --corpus data/processed/train/corpus.txt \
    --out data/processed/train/pairs.jsonl && \
python scripts/mine_hard_negatives.py \
    --corpus data/processed/train/corpus.txt \
    --pairs data/processed/train/pairs.jsonl \
    --out data/interim/negative_mining/train_bm25.jsonl
```

---

## 🐛 פתרון בעיות

### ImportError: No module named 'rank_bm25'

```bash
pip install rank-bm25
# או
uv sync
```

### שאילתות לא טובות

**פתרון 1**: ערוך תבניות
```python
# בקובץ src/data/pair_generation.py
HEBREW_TEMPLATES = [
    "מה זה {topic}?",
    "הסבר על {topic}",
    # הוסף תבניות שלך כאן
]
```

**פתרון 2**: השתמש ב-LLM
```bash
export OPENAI_API_KEY="your-key"
python scripts/generate_pairs.py --use-llm
```

### BM25 איטי

**פתרון**: הקטן את `--num-candidates`
```bash
python scripts/mine_hard_negatives.py \
    --num-candidates 10 \  # במקום 20
    --num-negatives 1       # במקום 2
```

---

## ✅ סיכום - צ'קליסט

- [ ] הותקן `rank-bm25` ו-`tqdm`
- [ ] `pairs.jsonl` נוצר בהצלחה
- [ ] כל שורה ב-`pairs.jsonl` מכילה: query, positive, doc_id
- [ ] השאילתות נראות טבעיות ובעברית
- [ ] `train_bm25.jsonl` נוצר עם hard negatives
- [ ] כל שורה מכילה `hard_negatives` list
- [ ] Hard negatives דומים אך לא זהים ל-positive

**אם כל הצ'קליסט עבר ✅ → שלב 2 מוכן!**

**הבא: שלב 3 - אימון המודל** 🎯

