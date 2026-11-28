# Bitcoin Next-Day Price Prediction

A two-stage model that predicts tomorrow's BTC price. A BiLSTM predicts the
next-day return from 45 days of BTC/ETH/BTT features. Then an XGBoost model
corrects its errors, but only if that does better on validation. A FastAPI
backend and a simple web page serve the predictions.

## Setup

Requires Python 3.10+.

```bash
git clone https://github.com/Lingesh-08/bitcoin-prediction.git
cd bitcoin-prediction
python -m venv .venv
.venv\Scripts\activate        # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

Daily price CSVs for BTC, ETH and BTT are included in `data/`. Each one needs
at least `date` and `close` columns.

## Usage

| Command | What it does |
|---|---|
| `python main.py` | Full pipeline: train, evaluate, and save a report and chart to `outputs/` |
| `python train_and_save.py` | Train once and save the model to `models_ckpt/` |
| `python demo_predict.py` | Print tomorrow's prediction (run `train_and_save.py` first) |
| `uvicorn api.app:app --port 8000` | Start the web app at http://localhost:8000 (API docs at `/docs`) |
| `python hyperparameter_search.py --trials 15` | Tune hyperparameters |
| `python feature_glossary.py` | Explain every feature the model uses |
| `pytest tests/ -v` | Run the tests |

## Project layout

- `data_loader.py`, `feature_engineering.py`, `sequence_builder.py`: load the data and build features
- `models/bilstm.py`, `train_lstm.py`: Stage 1 (BiLSTM)
- `residual_xgboost.py`: Stage 2 (XGBoost correction)
- `evaluate.py`, `visualize.py`: compute metrics and draw charts
- `api/`, `frontend/`: the REST API and web page
- `experiments/`: approaches that were tried and set aside
