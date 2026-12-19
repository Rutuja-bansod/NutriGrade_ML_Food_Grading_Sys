# NutriScore Recommender

Flask API that takes a product barcode and returns healthier alternatives from the
Open Food Facts data. Products are compared on name and ingredients using TF-IDF and
cosine similarity, and only items with a better (lower) NutriScore are suggested.

## Project layout

| File | Purpose |
| --- | --- |
| `backend.py` | Flask app and API routes |
| `ai_model.py` | Recommender: data loading, TF-IDF similarity, ranking |
| `train_vectorizer.py` | Fits and saves the TF-IDF vectorizer |
| `evaluate.py` | Offline evaluation (precision@k, MRR, similarity, health gain) |
| `data/products.csv` | Cleaned product dataset |
| `model/tfidf_vectorizer.pkl` | Saved vectorizer |
| `templates/index.html` | Small test page served at `/` |

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python backend.py
```

Open http://localhost:5000 or call the API directly:

```bash
curl -X POST http://localhost:5000/api/analyze \
  -H "Content-Type: application/json" \
  -d '{"barcode": "7730009", "top_n": 4}'
```

`top_n` is optional (default 4, max 20). `GET /health` returns `{"status": "ok"}`.

## Configuration

All optional environment variables:

| Variable | Default |
| --- | --- |
| `PORT` | `5000` |
| `HOST` | `0.0.0.0` |
| `FLASK_DEBUG` | off (set to `1` to enable) |
| `CORS_ORIGINS` | `*` (comma separated list) |
| `DATASET_PATH` | `data/products.csv` |
| `VECTORIZER_PATH` | `model/tfidf_vectorizer.pkl` |

## Deploy (Render)

Build command: `pip install -r requirements.txt`
Start command: `gunicorn backend:app`

## Retrain and evaluate

```bash
python train_vectorizer.py --max-features 30000
python evaluate.py --samples 1000 --threshold 0.3 --seed 42
```

The vectorizer in `model/` was saved with scikit-learn 1.2.2, so keep that version
(see `requirements.txt`) or retrain it.

`evaluate.py` measures plain nearest neighbours, before the "healthier only" filter the
API applies. Sample run (1000 products, k=5, threshold 0.3, seed 42):
precision@5 0.353, MRR 0.463, average top-5 similarity 0.700.
