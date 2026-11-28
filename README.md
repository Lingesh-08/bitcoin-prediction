# Bitcoin Next-Day Price Prediction

A two-stage forecasting pipeline for Bitcoin's next-day price, plus a
REST API to serve it. Started from the paper *"Predicting Bitcoin
Prices in Block Chain Market using Neural Network"* as a reference for
the general approach — not as a spec to match line-for-line. Several
design choices below deliberately diverge from the paper once real
data showed a better path (see the changelog at the bottom).

## The method, in one sentence

A BiLSTM predicts tomorrow's BTC **return** from 45 days of ~85
engineered features across BTC/ETH/BTT (Stage 1); an XGBoost model
trained on the BiLSTM's own errors *optionally* corrects that
prediction, kept only if it actually beats Stage 1 alone on a
validation set (Stage 2).

This is **one pipeline**, not several competing models. An earlier
version of this project also tried a separate "retrain from scratch
every day" adaptive baseline; it's been dropped from the main pipeline
(see `experiments/README.md`) in favor of keeping one method that's
fully understood end to end.

## Project layout

| File | What it does |
|---|---|
| `data_loader.py` | Loads and time-synchronizes BTC/ETH/BTT daily CSVs |
| `feature_engineering.py` | Builds ~90 features, filters near-duplicates down to ~85 |
| `models/bilstm.py` | The BiLSTM (Stage 1) architecture |
| `train_lstm.py` | Training loop (early stopping, AdamW, Smooth L1 loss) |
| `residual_xgboost.py` | The XGBoost residual-correction model (Stage 2) |
| `evaluate.py` | MAE, RMSE, MAPE, R², significance testing |
| `visualize.py` | 2-panel prediction/error chart |
| `main.py` | Runs the full pipeline, prints/saves the comparison report |
| `persistence.py` | Save/load a trained model's artifacts |
| `train_and_save.py` | Train once, persist for serving |
| `api/` | FastAPI service — serves live predictions over HTTP |
| `hyperparameter_search.py` | Automated tuning against your own data |
| `feature_glossary.py` | Prints/exports what every feature column means, with real sample values from your data |
| `tests/` | 21 pytest tests, including regressions for every real bug found |
| `experiments/` | Code tried and set aside (see its own README) |

## Setup

```bash
pip install -r requirements.txt
```

## Get the data

Daily OHLC price history for BTC, ETH, and BTT (e.g. from Kaggle's
`crypto-currencies-daily-prices` dataset, or any source with the same
shape). Place three CSVs, each needing at least `date` and `close`
columns, here:

```
data/btc.csv
data/eth.csv
data/btt.csv
```

`data_loader.py`'s `_load_single()` lower-cases column names and
auto-detects `date`/`close`/`open`/`high`/`low`/`volume` — rename
anything that doesn't match.

## Run the pipeline

```bash
python main.py
```

This will:
1. Load & time-synchronize BTC/ETH/BTT
2. Engineer ~90 features → correlation-filter to the final set
3. Train the Stage 1 BiLSTM on next-day returns
4. Train the Stage 2 XGBoost correction, keep it only if validation says it helps
5. Print a performance report (Stage 1 alone vs. Final Model, as an
   ablation showing whether Stage 2 earned its place) and save it to
   `outputs/performance_table.csv`
6. Save a 2-panel chart to `outputs/prediction_report.png`

## See what the features actually mean

```bash
python feature_glossary.py
```

Prints every feature the model uses, grouped by category, with a
plain-language description and a real value pulled from the most
recent row of *your* data. Also saves `outputs/feature_glossary.xlsx`
— open it directly in Excel: one "All Features" sheet plus a separate
tab per category (price-based, volatility, technical, momentum,
cross-asset), columns auto-sized. A plain `feature_glossary.csv` is
saved alongside it too, if you'd rather load it elsewhere.

## The simplest way to see a prediction

```bash
python train_and_save.py    # once
python demo_predict.py      # any time after
```

No HTTP, no curl, no JSON — reads your `data/*.csv`, prints one
prediction to the terminal. This is exactly what the API does
internally; this script just shows that same logic directly, useful
for confirming everything works or for understanding the flow before
touching the API at all.

## Serving predictions via a REST API + a real frontend

```bash
python train_and_save.py        # train once, save to models_ckpt/
uvicorn api.app:app --reload --port 8000
```

Then open **http://localhost:8000** in a browser — this is a real,
working webpage (`frontend/index.html`), not the API docs. Click
"Get Tomorrow's Prediction" and it calls the backend and displays a
real result. See `backend_frontend_explained.md` for exactly what's
happening when you click it and why it's built this way.

Developer-facing API docs are still available separately at
**http://localhost:8000/docs** (FastAPI's auto-generated interactive
documentation, built from `api/schemas.py`).

Endpoints:
```bash
curl http://localhost:8000/health
curl http://localhost:8000/model/info
curl http://localhost:8000/predict/latest          # no body needed -- reads data/*.csv itself, powers the frontend button
curl -X POST http://localhost:8000/predict/next-day \
     -H "Content-Type: application/json" \
     -d '{"btc": [...at least ~80 daily rows...], "eth": [...], "btt": [...]}'
```

You need **both terminals running at once**: `uvicorn` in one
(it's a long-running server, it doesn't exit), and `curl`/browser
requests in another. `train_and_save.py` only needs to run once before
you start the server — it's a separate, one-time step, not something
that runs alongside `uvicorn`.

## Running the tests

```bash
pytest tests/ -v
```

21 tests. Several are **regression tests for specific real bugs found
while building this** (see the changelog) — each one exists so that
bug can't silently come back:

- `test_bilstm.py` — the `LayerNorm(1)` bug (changelog #2)
- `test_residual_xgboost.py` — the `day_index` bug (changelog #4)
- `test_config_hotswap.py` — the stale-default-argument bug (changelog #6)
- `test_feature_engineering.py`, `test_evaluate.py` — correctness checks on the feature/metric math
- `test_api.py` — hits all three live endpoints; API tests skip automatically if no model has been trained yet

## Tuning hyperparameters

```bash
python hyperparameter_search.py --trials 15
```

Randomly samples hidden size, dropout, sequence length, and learning
rate; trains a full model per combination. Also computes the naive
"tomorrow = today" baseline's validation error once, up front, and
uses it as the actual selection criterion — **configs that beat naive
are always ranked above configs that don't**, and only among
beats-naive configs does lowest MAE decide the winner. This matters:
minimizing raw MAE alone doesn't guarantee a config is actually
useful, only that it's the least-wrong option among what was tried.
If nothing in a run beats naive, the script says so explicitly rather
than quietly handing you a "best" config that isn't actually good.
Writes the winner to `best_hyperparameters.json`. The current
`config.py` defaults already reflect a completed search on this
project's data — rerun it if you change datasets, feature sets, or
want to search a wider space.

## What about Docker?

There's no `Dockerfile` in this version of the project. It was tried
in an earlier pass but removed — containerizing isn't necessary to
demonstrate the ML + API work here, and a Docker setup nobody can run
or explain isn't a resume asset. If you later want it (e.g. for a
specific job posting that calls it out), that's a small, well-scoped
addition to come back to on its own.

## Notes on model size vs. the paper

The paper's LSTM has ~2.8M parameters; this one has ~150K. A larger
model isn't a strict upgrade without more data to justify it — the
current size, once tuned, outperforms the paper's reported ~1.48% MAE
(rolling daily) on this project's validation data (~1.30% MAE after
tuning). Model size is one more thing you could push on, not something
this project is currently blocked on.

---

## Changelog — real bugs found running this on real data

Each entry below came from actually running the code on real BTC/ETH/BTT
data and encountering a real, wrong result — not from code review.
Synthetic test data (used throughout development to check the code
*runs*) cannot surface any of these; only a genuine end-to-end run with
real numbers can.

1. **XGBoost's feature-importance table showed all zeros.** It looked
   up features under generic placeholder names (`"f0"`, `"f1"`...),
   but XGBoost stores the *actual* column names when trained on a
   labeled table. Fixed the lookup.

2. **The "retrain every day" experiment (now in `experiments/`) was
   ~99% wrong.** Root cause: `nn.LayerNorm(1)` is mathematically
   degenerate — normalizing a single-number input always outputs
   exactly 0, no matter the value. That model fed the network one
   price at a time, so every input was silently zeroed before the
   network ever saw it. Fixed by skipping that normalization step for
   single-feature inputs (still relevant even though that experiment
   isn't in the main pipeline anymore — the same model class is
   used elsewhere).

3. **The main BiLSTM had negative R²** (worse than just guessing the
   average price), despite training loss looking healthy. Root cause:
   it was trained to output the raw dollar price directly. Real BTC
   prices span a huge range over a few years (e.g. $16k–$70k+), so a
   network has to correctly extrapolate to whatever price regime shows
   up later — a hard, brittle thing to ask of it. Fixed by training on
   next-day **return** (a small, bounded, roughly stationary number)
   instead, then reconstructing the price as
   `last_close * (1 + predicted_return)`.

4. **The XGBoost correction stage was making predictions worse.** One
   of its 5 input features, `day_index`, was built as a position
   counter (`0, 1, 2, ...`) that reset to 0 every time the function
   ran — once for training data, once for test data — so "day_index=5"
   meant a different real calendar date depending on context, and
   XGBoost had learned a pattern from training that didn't carry over.
   Replaced with day-of-week, which is well-defined everywhere.

5. **Safeguard, not a bug:** once bug #3 was fixed, the base LSTM
   became accurate enough that XGBoost sometimes had nothing useful
   left to correct, and could add noise instead. `main.py` now checks
   both options against a validation set and only keeps Stage 2 if it
   actually wins there — so the final pipeline can never come out
   worse than Stage 1 alone.

6. **Hyperparameter tuning was silently doing nothing.** Several
   functions had defaults written like
   `hidden_size: int = config.LSTM_HIDDEN_SIZE`. In Python, default
   argument values are evaluated **once, at import time** — so code
   that changes `config.LSTM_HIDDEN_SIZE` afterward (exactly what
   `hyperparameter_search.py` needs to do between trials) had zero
   effect. Every "trial" was silently training an identical model.
   Caught this by noticing two different `SEQUENCE_LENGTH` settings
   produced byte-identical results. Fixed by resolving `config.*`
   inside each function body instead of in the signature.

7. **Consolidation.** The project used to run three parallel tracks
   (base LSTM, LSTM+XGBoost, and a separate daily-retraining model).
   Once each was individually debugged, the daily-retraining track
   still didn't outperform a properly-tuned version of the main
   pipeline, while adding real complexity of its own. Removed it from
   the primary pipeline (kept in `experiments/` if you want to look at
   it) in favor of one method, fully explainable end to end.

8. **An honest finding, not a bug: hyperparameter tuning by raw MAE
   doesn't guarantee beating the naive baseline.** After the fixes
   above, a real run on real data showed the tuned model at R²=0.953,
   *very slightly below* the naive "tomorrow = today" baseline's
   R²=0.957. Minimizing validation MAE only tells you a config is the
   *least wrong among what was tried* — it says nothing about whether
   it's actually better than doing nothing. `main.py` now reports the
   naive baseline directly in every run's output, and
   `hyperparameter_search.py` now computes it once up front and uses
   "beats naive" as the primary ranking criterion (lowest MAE only
   breaks ties among configs that already clear that bar) — and prints
   an explicit warning if nothing in a search run does. This is a
   genuinely useful thing to be able to discuss in an interview:
   efficient daily financial markets are hard to beat, and honestly
   measuring that (rather than only reporting flattering numbers) is
   the more defensible position.
