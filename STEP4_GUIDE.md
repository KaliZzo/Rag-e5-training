# שלב 4 - הערכה + בניית אינדקס + שרת

## 📋 סקירה

שלב זה כולל:
1. **הערכת מודל** - מדידת ביצועים (MRR, Recall@10, NDCG@10)
2. **בניית אינדקס** - FAISS index לחיפוש מהיר
3. **API Server** - FastAPI endpoint להטמעות וחיפוש

---

## 🎯 שלב 4.1: הערכת המודל

### דרישות מקדימות
- ✅ מודל מאומן (מ-שלב 3)
- ✅ test pairs (`data/processed/test/pairs.jsonl`)

### הרצה

```bash
python scripts/evaluate.py \
    --model-dir models/checkpoints/e5_he_baseline \
    --test-pairs data/processed/test/pairs.jsonl \
    --output models/checkpoints/e5_he_baseline/metrics.json
```

### פלט מצופה

```
============================================================
Evaluation Results
============================================================
MRR                 : 0.8234
MAP                 : 0.7891
Recall@1            : 0.6543
Recall@5            : 0.8765
Recall@10           : 0.9234
NDCG@10             : 0.8456
============================================================

✓ Results saved to: models/checkpoints/e5_he_baseline/metrics.json
```

### פורמט metrics.json

```json
{
  "MRR": 0.8234,
  "MAP": 0.7891,
  "Recall@1": 0.6543,
  "Recall@5": 0.8765,
  "Recall@10": 0.9234,
  "Precision@10": 0.1234,
  "NDCG@10": 0.8456
}
```

### מה המספרים אומרים?

| Metric | טווח | משמעות | ערך טוב |
|--------|------|--------|---------|
| **MRR** | 0-1 | ממוצע 1/rank של מסמך רלוונטי ראשון | >0.7 |
| **Recall@10** | 0-1 | % מסמכים רלוונטיים ב-top 10 | >0.85 |
| **NDCG@10** | 0-1 | איכות הדירוג (נותן משקל לדירוג) | >0.75 |

---

## 🗂️ שלב 4.2: בניית אינדקס (FAISS)

### למה צריך Index?

ללא index: חיפוש על 100K מסמכים = **איטי** (כמה שניות)  
עם index: חיפוש על 100K מסמכים = **מהיר** (מילישניות)

### הרצה

```bash
python scripts/build_index.py \
    --model-dir models/production/v1.0.0/model \
    --corpus data/processed/train/corpus.txt data/processed/val/corpus.txt \
    --output models/production/v1.0.0/index \
    --index-type flat
```

### סוגי Index

| Type | מהירות | דיוק | מתאים ל |
|------|--------|------|---------|
| **flat** | איטי | 100% | <100K docs (recommended) |
| **ivf** | מהיר | ~95% | 100K-1M docs |
| **hnsw** | מהיר מאוד | ~98% | >1M docs |

### תוצרים

```
models/production/v1.0.0/index/
├── faiss.index        # FAISS index
├── corpus.pkl         # Original passages (for retrieval)
└── metadata.json      # Index metadata
```

---

## 🚀 שלב 4.3: הפעלת API Server

### התקנה

```bash
uv sync --extra serve

# או
pip install fastapi uvicorn[standard]
```

### הרצה

```bash
# אופציה 1: דרך הסקריפט
python scripts/serve.py \
    --model-path models/production/v1.0.0/model \
    --index-path models/production/v1.0.0/index \
    --port 8000

# אופציה 2: דרך uvicorn ישירות
MODEL_PATH=models/production/v1.0.0/model \
INDEX_PATH=models/production/v1.0.0/index \
uvicorn src.serving.api:app --host 0.0.0.0 --port 8000

# אופציה 3: דרך Docker
docker-compose up serve
```

### API Endpoints

#### 1. Health Check
```bash
curl http://localhost:8000/health
```

Response:
```json
{
  "status": "healthy",
  "model_loaded": true,
  "index_loaded": true,
  "corpus_size": 10000
}
```

#### 2. Embed Texts
```bash
curl -X POST http://localhost:8000/embed \
  -H "Content-Type: application/json" \
  -d '{
    "texts": ["שלום עולם"],
    "is_query": true
  }'
```

Response:
```json
{
  "embeddings": [[0.123, -0.456, ...]],
  "dimension": 768,
  "count": 1
}
```

#### 3. Search
```bash
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{
    "query": "מה זה ישראל?",
    "top_k": 5
  }'
```

Response:
```json
{
  "query": "מה זה ישראל?",
  "results": [
    {
      "text": "ישראל היא מדינה...",
      "score": 0.923,
      "rank": 1
    },
    {
      "text": "המדינה הוקמה ב...",
      "score": 0.845,
      "rank": 2
    }
  ],
  "total_retrieved": 5
}
```

#### 4. API Documentation

פתח בדפדפן: **http://localhost:8000/docs**

יש Swagger UI אוטומטי! 🎉

---

## 🐳 שלב 4.4: Docker Deployment

### Build & Run

```bash
# Build
docker-compose build serve

# Run
docker-compose up serve

# Or in background
docker-compose up -d serve
```

### הגדרת סביבה

ערוך `docker-compose.yml`:

```yaml
serve:
  environment:
    - MODEL_PATH=/app/models/v1.0.0/model
    - INDEX_PATH=/app/models/v1.0.0/index
    - LOG_LEVEL=info
  volumes:
    - ./models/production:/app/models:ro
```

### בדיקה

```bash
# Health check
curl http://localhost:8000/health

# Test search
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "בדיקה", "top_k": 3}'
```

---

## 🔄 Pipeline מלא - שלב 4

```bash
# 1. הערכת מודל
python scripts/evaluate.py \
    --model-dir models/checkpoints/e5_he_baseline \
    --test-pairs data/processed/test/pairs.jsonl \
    --output experiments/runs/exp001_baseline/metrics/test_metrics.json

# 2. העתקה ל-production
python scripts/promote_to_production.py \
    --model-path models/checkpoints/e5_he_baseline \
    --version v1.0.0 \
    --description "Baseline E5-base on Hebrew"

# 3. בניית index
python scripts/build_index.py \
    --model-dir models/production/v1.0.0/model \
    --corpus data/processed/train/corpus.txt \
              data/processed/val/corpus.txt \
    --output models/production/v1.0.0/index \
    --index-type flat

# 4. הרצת API
python scripts/serve.py \
    --model-path models/production/v1.0.0/model \
    --index-path models/production/v1.0.0/index
```

---

## 📊 בדיקות ביצועים

### Latency Test

```bash
# חיפוש יחיד
time curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "מה זה בינה מלאכותית?", "top_k": 10}'

# Batch embedding
time curl -X POST http://localhost:8000/embed \
  -H "Content-Type: application/json" \
  -d '{"texts": ["שאלה 1", "שאלה 2", "שאלה 3"], "is_query": true}'
```

**ביצועים צפויים:**
- **Embedding (1 text):** 10-50ms (GPU) / 50-200ms (CPU)
- **Search (top 10):** 1-10ms (with FAISS flat)
- **Search (top 10):** <1ms (with HNSW on large corpus)

---

## 🧪 בדיקות אוטומטיות

```python
# Test embedding
import requests

response = requests.post(
    "http://localhost:8000/embed",
    json={"texts": ["שלום"], "is_query": True}
)
print(f"Embedding dim: {response.json()['dimension']}")

# Test search
response = requests.post(
    "http://localhost:8000/search",
    json={"query": "מה זה Python?", "top_k": 5}
)
print(f"Found {len(response.json()['results'])} results")
```

---

## 🔧 אופטימיזציות

### 1. Caching

Cache מופעל אוטומטית:
- שאילתות חוזרות → מהיר פי 10-100
- Stats: `http://localhost:8000/stats`

### 2. Batch Processing

```python
# טוב: batch של 10
POST /embed {"texts": ["q1", "q2", ..., "q10"]}

# לא טוב: 10 קריאות נפרדות
POST /embed {"texts": ["q1"]}  # x10
```

### 3. Index Type

לקורפוס >100K:
```bash
# HNSW = מהיר + מדויק
python scripts/build_index.py --index-type hnsw
```

---

## ✅ סיכום - צ'קליסט

- [ ] `scripts/evaluate.py` רץ בהצלחה
- [ ] `metrics.json` נוצר עם MRR, Recall, NDCG
- [ ] Index נבנה ב-`models/production/v1.0.0/index/`
- [ ] API server עולה: `http://localhost:8000/health` מחזיר "healthy"
- [ ] `/search` endpoint עובד ומחזיר תוצאות
- [ ] `/embed` endpoint עובד
- [ ] (אופציונלי) Docker serve עובד

**אם כל הצ'קליסט עבר ✅ → שלב 4 הושלם!**

**הפרויקט מוכן לייצור! 🎉**

---

## 📚 API Documentation

פתח בדפדפן: **http://localhost:8000/docs**

תקבל Swagger UI מלא עם:
- Try-it-out לכל endpoint
- Schema documentation
- Example requests/responses

---

## 🔐 Production Checklist

לפני הוצאה לפרודקשן:
- [ ] הוסף authentication (API keys)
- [ ] הוסף rate limiting
- [ ] הגדר CORS אם צריך
- [ ] הוסף monitoring (Prometheus/Grafana)
- [ ] הגדר logging ל-file
- [ ] בדיקות עומס (load testing)

