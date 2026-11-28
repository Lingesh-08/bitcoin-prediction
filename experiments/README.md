# Experiments (not part of the main pipeline)

## rolling_daily.py

An adaptive baseline that retrains a small model from scratch every
single day, using only BTC's own recent prices (no ETH/BTT, no
technical indicators). This was inspired by a similar idea in the
reference paper, where it was reported as the best-performing approach.

**Why it's here and not in `main.py`:** after fixing the bugs that were
originally making it perform terribly (see the main README's
changelog, entries #2), it worked -- but it didn't outperform a
properly hyperparameter-tuned version of this project's main BiLSTM
pipeline, while adding a lot of extra moving parts: its own online
training loop, its own per-day normalization scheme, its own set of
edge cases (cold start, data leakage risks in the rolling window,
catastrophic-drift risk from repeated retraining). For a project meant
to be fully understood and clearly explainable (interview-ready, not
just "it ran once and produced a number"), one well-tuned method beats
two partially-understood ones.

If you want to explore it anyway, the code is untouched and still
functional -- it's just disconnected from `main.py`, `train_and_save.py`,
and the API. You'd need to wire it back in yourself (see the git
history / the project's earlier README revisions for how `main.py`
used to call it, if you have that saved).
