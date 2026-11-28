"""
Configuration for the BiLSTM + XGBoost residual-correction Bitcoin
price forecasting pipeline.

This project started from the paper "Predicting Bitcoin Prices in
Block Chain Market using Neural Network" as a REFERENCE for the
general approach (BiLSTM base model, residual-correction second
stage, feature categories) -- not as a spec to match exactly. Several
values below were changed from the paper's stated numbers after
tuning against this project's own data with hyperparameter_search.py;
each is commented with which is which.
"""

import os

# ---------------------------------------------------------------- #
# Paths
# ---------------------------------------------------------------- #
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models_ckpt")

# Expected raw CSV files. Place them here as:
#   data/btc.csv, data/eth.csv, data/btt.csv
BTC_CSV = os.path.join(DATA_DIR, "btc.csv")
ETH_CSV = os.path.join(DATA_DIR, "eth.csv")
BTT_CSV = os.path.join(DATA_DIR, "btt.csv")

# ---------------------------------------------------------------- #
# Data window
# ---------------------------------------------------------------- #
# Floor on how far back to look when loading data (data_loader.py drops
# any rows before this date). Not otherwise load-bearing -- the actual
# train/val/test split is purely chronological on whatever data remains
# after this filter, see data_loader.train_val_test_split().
TRAIN_START = "2020-01-01"

# ---------------------------------------------------------------- #
# Feature engineering
# ~90 raw features -> correlation filter (>0.95) removes near-duplicates
# ---------------------------------------------------------------- #
CORRELATION_THRESHOLD = 0.95

# ---------------------------------------------------------------- #
# Sequence / windowing
# ---------------------------------------------------------------- #
# TUNED (was 30, the paper's value) -- hyperparameter_search.py found
# 45 days of input history gave the lowest validation error on this
# project's data. Longer sequences let the model see more of the
# medium-term trend before predicting the next day.
SEQUENCE_LENGTH = 45
BATCH_SIZE = 32

# ---------------------------------------------------------------- #
# BiLSTM architecture ("shallow" -- a single bidirectional LSTM layer,
# not a deep stack, matching the paper's general design choice)
# ---------------------------------------------------------------- #
LSTM_HIDDEN_SIZE = 64
LSTM_NUM_LAYERS = 1
# TUNED (was 0.2, the paper's value) -- 0.3 won the validation search.
# More dropout helping suggests the smaller, tuned model benefits from
# a bit more regularization than the paper's larger (2.8M-parameter)
# network needed.
LSTM_DROPOUT = 0.3
ATTENTION_HEADS = 4
USE_ATTENTION = True
USE_BATCHNORM = True

# ---------------------------------------------------------------- #
# Training
# ---------------------------------------------------------------- #
MAX_EPOCHS = 50
EARLY_STOPPING_PATIENCE = 8
LR_MIN = 5e-4                    # lower end of the differential-LR range (LSTM backbone)
# TUNED (was 1e-3, the paper's value) -- 2e-3 won the validation search
# for the prediction head's learning rate.
LR_MAX = 2e-3
WEIGHT_DECAY = 1e-4              # AdamW
LOSS_BETA = 0.02                 # Smooth L1 (Huber) loss beta -- tuned for
                                  # return-scale targets (~0.01-0.05 typical
                                  # daily crypto move); a beta of 1.0 (a raw
                                  # price-scale value) would sit far outside
                                  # that range and behave as plain L1 always.

# ---------------------------------------------------------------- #
# XGBoost residual-correction model (Stage 2)
# Kept at commonly-used defaults for a small correction model; not
# separately tuned yet -- a reasonable next step if you want to push
# further (see hyperparameter_search.py, which currently only searches
# the LSTM's hyperparameters).
# ---------------------------------------------------------------- #
XGB_N_ESTIMATORS = 100
XGB_MAX_DEPTH = 4
XGB_LEARNING_RATE = 0.1

# The 5 features Stage 2 sees. day_index is day-of-week (0=Monday), NOT
# a position counter -- see README changelog #4 for why that distinction
# mattered.
XGB_CORRECTION_FEATURES = [
    "lstm_prediction",
    "last_close_price",
    "volatility_10d",
    "moving_avg_5d",
    "day_index",
]

RANDOM_SEED = 42
