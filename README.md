# Embedding-RAG: Hebrew Embedding Model Training

Hebrew-focused embedding model training pipeline with RAG capabilities.

## 🚀 Quick Start

### Installation

```bash
# Using uv (recommended)
uv pip install -e ".[dev]"

# Or with pip
pip install -e ".[dev]"
```

### Download Hebrew Data (OSCAR)

```python
from datasets import load_dataset

# Download OSCAR Hebrew corpus
dataset = load_dataset("oscar-corpus/OSCAR-2301", "he", split="train")

# Save to data/raw/docs/
dataset.to_json("data/raw/docs/oscar_hebrew.jsonl")
```

Or using the CLI:

```bash
# Download OSCAR Hebrew
python scripts/download_oscar.py --output data/raw/docs/oscar_hebrew.jsonl --max-samples 100000
```

### Hebrew Wikipedia

Download from: https://dumps.wikimedia.org/hewiki/latest/hewiki-latest-pages-articles.xml.bz2

```bash
cd data/raw/docs/
wget https://dumps.wikimedia.org/hewiki/latest/hewiki-latest-pages-articles.xml.bz2
bzip2 -d hewiki-latest-pages-articles.xml.bz2
```

## 📁 Project Structure

```
Embedding-Rag/
├── data/
│   ├── raw/              # Raw source files
│   ├── interim/          # Intermediate processed data
│   └── processed/        # Final train/val/test splits
├── src/                  # Source code
│   ├── data/            # Data processing
│   ├── tokenizer/       # Tokenizer utilities
│   ├── models/          # Model definitions
│   ├── training/        # Training logic
│   ├── evaluation/      # Evaluation metrics
│   ├── serving/         # API serving
│   └── utils/           # Utilities
├── scripts/             # CLI scripts
├── configs/             # Hydra configs
└── experiments/         # Training runs & artifacts
```

## 🔧 Usage

### Step 1: Preprocess Data

```bash
# Process all data in data/raw/docs/
python scripts/preprocess_data.py

# With custom config
python scripts/preprocess_data.py data.min_words=100 data.max_words=250
```

This will:
1. Extract text from XML/HTML/JSON/TXT files
2. Clean and normalize text
3. Split into passages (80-300 words)
4. Deduplicate
5. Split train/val/test (80/10/10)
6. Save to `data/processed/{train,val,test}/corpus.txt`

### Step 2: Generate Query-Passage Pairs

```bash
# Generate queries for each passage
python scripts/generate_pairs.py \
    --corpus data/processed/train/corpus.txt \
    --out data/processed/train/pairs.jsonl \
    --queries-per-passage 2

# Mine hard negatives (optional but recommended)
python scripts/mine_hard_negatives.py \
    --corpus data/processed/train/corpus.txt \
    --pairs data/processed/train/pairs.jsonl \
    --out data/interim/negative_mining/train_bm25.jsonl
```

See [STEP2_GUIDE.md](STEP2_GUIDE.md) for details.

### Step 3: Train Embedding Model

```bash
# Train with default config
python scripts/train.py experiment=baseline

# Or with custom parameters
python scripts/train.py \
    experiment=baseline \
    training.epochs=2 \
    training.batch_size=32 \
    training.fp16=true

# Promote to production
python scripts/promote_to_production.py \
    --model-path models/checkpoints/e5_he_baseline \
    --version v1.0.0 \
    --description "Baseline E5-base on Hebrew"
```

See [STEP3_GUIDE.md](STEP3_GUIDE.md) for details.

### Step 4: Evaluate Model

```bash
python scripts/evaluate.py \
    --model-dir models/checkpoints/e5_he_baseline \
    --test-pairs data/processed/test/pairs.jsonl \
    --output experiments/runs/exp001_baseline/metrics/test_metrics.json
```

See [STEP4_GUIDE.md](STEP4_GUIDE.md) for details.

### Step 5: Build Index & Serve

```bash
# Build FAISS index
python scripts/build_index.py \
    --model-dir models/production/v1.0.0/model \
    --corpus data/processed/train/corpus.txt \
    --output models/production/v1.0.0/index

# Start API server
python scripts/serve.py \
    --model-path models/production/v1.0.0/model \
    --index-path models/production/v1.0.0/index

# API docs: http://localhost:8000/docs
```

## 🐳 Docker

```bash
# Train
docker-compose up train

# Serve
docker-compose up serve

# MLflow UI
docker-compose up mlflow
# Open http://localhost:5000
```

## 📊 Data Sources

### Hebrew Corpora (Legal & Accessible)

1. **OSCAR** (Recommended)
   - Source: Common Crawl, filtered
   - HuggingFace: `oscar-corpus/OSCAR-2301`
   - Language: Hebrew (`he`)

2. **Wikipedia Hebrew**
   - Dumps: https://dumps.wikimedia.org/hewiki/
   - License: CC-BY-SA

3. **CC100**
   - HuggingFace: `cc100`
   - Language: Hebrew (`he`)

4. **mC4**
   - HuggingFace: `mc4`
   - Language: Hebrew (`he`)

## 🛠️ Development

```bash
# Install dev dependencies
uv pip install -e ".[dev]"

# Format code
black .
isort .

# Type check
mypy src/

# Run tests
pytest tests/
```

## 📝 Configuration

Main config: `configs/config.yaml`

Override with Hydra:
```bash
python scripts/preprocess_data.py \
    data.min_words=100 \
    data.dedup_threshold=0.9 \
    logging.level=DEBUG
```

## 📄 License

See LICENSE file.

