# InfluenceLens

A Chrome extension + Flask API that analyzes sentiment across a YouTube
video's comments — sentiment breakdown, word cloud, sentiment-over-time
trend, and per-comment labels.

## Components

- **`chrome-extension/`** — the browser extension UI. See its own
  [README](chrome-extension/README.md) for setup.
- **`flask_app/`** — the prediction API the extension calls
  (`/predict`, `/predict_with_timestamps`, `/generate_chart`,
  `/generate_wordcloud`, `/generate_trend_graph`).
- **`src/`** + **`dvc.yaml`** — the training pipeline: data ingestion →
  preprocessing → TF-IDF + LightGBM model building (ADASYN oversampling,
  Optuna hyperparameter search) → evaluation → registration.
- **`postman/`** — a Postman collection covering all API endpoints.

## Model

- TF-IDF features (unigrams–trigrams, 10k features) + LightGBM classifier
  for 3-way sentiment (positive / neutral / negative).
- Class imbalance handled with **ADASYN** oversampling, applied only inside
  each training fold during hyperparameter search (never on the held-out
  fold) to avoid leaking synthetic samples into validation.
- Hyperparameters tuned with **Optuna** over stratified k-fold CV; every
  trial logged to MLflow.
- Baseline-vs-tuned comparison, evaluated on the held-out test set, is
  written to `reports/model_comparison.json` by
  `src/model/model_evaluation.py`.

## Quick start

```bash
pip install -r requirements.txt
dvc repro                 # trains the model end-to-end
cd flask_app && python app.py   # serves predictions on :5000
```

Then load `chrome-extension/` as an unpacked extension (see its README) and
point it at `http://localhost:5000`.

See [DEPLOYMENT.md](DEPLOYMENT.md) for Docker and AWS deployment.

## Project layout

    ├── chrome-extension   <- Browser extension (popup UI, options page)
    ├── flask_app          <- Prediction API served to the extension
    ├── src
    │   ├── data           <- Ingestion + preprocessing
    │   └── model          <- Training, evaluation, registration
    ├── postman            <- API test collection
    ├── data               <- raw/interim datasets (gitignored, dvc-managed)
    ├── models             <- (reserved for future serialized model variants)
    ├── notebooks          <- exploratory notebooks
    ├── dvc.yaml           <- pipeline stage definitions
    └── params.yaml        <- pipeline parameters
