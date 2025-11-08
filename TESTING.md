# 🧪 בדיקת Pipeline - מדריך מהיר

## בדיקות מהירות (ללא הורדת דאטה)

### 1. בדיקת יחידות (Unit Tests)

```bash
# הרץ את הבדיקות הבסיסיות
python tests/test_preprocess.py
```

זה יבדוק:
- ✅ ניקוי טקסט (HTML, URLs)
- ✅ חלוקה לפסקאות
- ✅ דדופליקציה
- ✅ פיצול train/val/test
- ✅ ניקוי Wikipedia markup

### 2. בדיקת Pipeline מלא (עם דאטה לדוגמה)

```bash
# יוצר דאטה לדוגמה ורץ את כל השלבים
python scripts/test_pipeline.py
```

**מה זה עושה:**
1. יוצר קבצים לדוגמה (TXT, HTML, JSONL) ב-`data/raw/docs/test/`
2. מריץ את כל ה-pipeline:
   - חילוץ מסמכים
   - ניקוי
   - חלוקה לפסקאות
   - דדופליקציה
   - פיצול train/val/test
3. שומר תוצאות ב-`data/processed/test_run/`

**פלט מצופה:**
```
✓ Extracted X documents
✓ Cleaned X documents
✓ Created X passages
✓ After deduplication: X passages
✓ Saved train: X passages
✓ Saved val: X passages
✓ Saved test: X passages
✅ Pipeline test completed successfully!
```

### 3. בדיקת קונפיגורציה

```bash
# בדוק שקבצי config תקינים
python -c "from omegaconf import OmegaConf; cfg = OmegaConf.load('configs/config.yaml'); print('✓ Config OK')"
```

## בדיקה עם דאטה אמיתי (קטן)

### 4. הורד דגימה קטנה מ-OSCAR

```bash
# הורד 1000 מסמכים בלבד
python scripts/download_oscar.py \
    --output data/raw/docs/oscar_sample.jsonl \
    --max-samples 1000
```

### 5. רוץ preprocessing על הדגימה

```bash
# עבד את הדגימה
python scripts/preprocess_data.py \
    data.raw_dir=data/raw/docs \
    data.processed_dir=data/processed \
    logging.level=INFO
```

**בדוק את התוצאות:**

```bash
# ספירת שורות
echo "Train passages:"
wc -l data/processed/train/corpus.txt

echo "Val passages:"
wc -l data/processed/val/corpus.txt

echo "Test passages:"
wc -l data/processed/test/corpus.txt

# הצג סטטיסטיקות
echo -e "\nStatistics:"
cat data/processed/train/stats.json | python -m json.tool

# הצג דוגמאות
echo -e "\nSample passages:"
head -3 data/processed/train/corpus.txt
```

## מה לחפש בתוצאות

### ✅ סימנים טובים:

1. **מספר פסקאות הגיוני:**
   - אם הורדת 1000 מסמכים, צפה ל-5,000-20,000 פסקאות

2. **אורך מילים תקין:**
   ```json
   {
     "avg_words_per_passage": 150-180,
     "min_words": 80,
     "max_words": 300
   }
   ```

3. **פסקאות נקיות:**
   - ללא HTML tags (`<p>`, `<div>`)
   - ללא URLs (`http://`, `www.`)
   - ללא emails
   - טקסט עברי קריא

4. **פיצול נכון:**
   - Train: ~80% מהדאטה
   - Val: ~10%
   - Test: ~10%

### ❌ סימני אזהרה:

1. **0 מסמכים/פסקאות** → בדוק שהקבצים ב-`data/raw/docs/`
2. **פסקאות קצרות מדי** (< 50 מילים) → שנה `data.min_words`
3. **HTML בתוצאות** → בעיה בניקוי
4. **כפילויות רבות** → הגבר `data.dedup_threshold`

## בדיקות מתקדמות

### בדוק ש-imports עובדים

```bash
python -c "
from src.data.extractors import extract_documents
from src.data.preprocessing import clean_text, split_into_passages
from src.utils.io import save_json, load_json
print('✅ All imports work!')
"
```

### בדוק Wikipedia XML (אם יש לך)

```bash
# הורד ויקיפדיה עברית (קובץ קטן לבדיקה)
# או השתמש בקובץ XML קיים

python -c "
from src.data.extractors import extract_from_xml_wikipedia
from pathlib import Path

# שנה לנתיב הקובץ שלך
xml_path = Path('data/raw/docs/hewiki-sample.xml')
if xml_path.exists():
    docs = extract_from_xml_wikipedia(xml_path)
    print(f'✅ Extracted {len(docs)} Wikipedia articles')
else:
    print('⚠️  No Wikipedia XML file found (optional)')
"
```

### בדוק encoding עברי

```bash
python -c "
text = 'שלום עולם! זהו טקסט בעברית עם ניקוד: שָׁלוֹם'
from src.data.preprocessing import clean_text
cleaned = clean_text(text)
print(f'Input:  {text}')
print(f'Output: {cleaned}')
print('✅ Hebrew encoding works!' if 'שלום' in cleaned else '❌ Encoding issue!')
"
```

## Pytest (אופציונלי)

אם רוצה להריץ עם pytest:

```bash
# התקן pytest אם עדיין לא
pip install pytest

# רוץ את כל הבדיקות
pytest tests/ -v

# רוץ בדיקה ספציפית
pytest tests/test_preprocess.py::test_clean_text -v
```

## תיקון בעיות נפוצות

### ImportError: No module named 'src'

```bash
# ודא שהתקנת את הפרויקט
pip install -e .

# או הוסף לPYTHONPATH
export PYTHONPATH="${PYTHONPATH}:/Users/nisim/Desktop/Embedding-Rag"
```

### BeautifulSoup not found

```bash
pip install beautifulsoup4 lxml
```

### Hydra config errors

```bash
# ודא שקובץ config קיים
ls -la configs/config.yaml

# בדוק syntax
python -c "from omegaconf import OmegaConf; OmegaConf.load('configs/config.yaml')"
```

## סיכום - צ'קליסט מהיר ✅

- [ ] `python tests/test_preprocess.py` עובד ללא שגיאות
- [ ] `python scripts/test_pipeline.py` יוצר קבצים ב-`data/processed/test_run/`
- [ ] הורדת דגימה מ-OSCAR עובדת
- [ ] `scripts/preprocess_data.py` רץ בהצלחה על דגימה
- [ ] קבצים `corpus.txt` ו-`stats.json` נוצרו
- [ ] הפסקאות נקיות וקריאות
- [ ] הפיצול train/val/test הגיוני (80/10/10)

**אם כל הצ'קליסט עבר ✅ → השלב הראשון עובד תקין!** 🎉

