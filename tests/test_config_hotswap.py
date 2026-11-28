"""
Regression test for the "stale default argument" bug: default parameter
values like `hidden_size: int = config.LSTM_HIDDEN_SIZE` are evaluated
ONCE at import time in Python, not per-call -- so changing config.* after
import (exactly what hyperparameter_search.py needs to do) silently had
no effect. Fixed by resolving config.* inside the function/constructor
body instead of in the signature.

Run: pytest tests/test_config_hotswap.py -v
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import config
from models.bilstm import BiLSTMAttentionForecaster
from sequence_builder import SequenceDataset


def test_bilstm_picks_up_config_change_after_import():
    config.LSTM_HIDDEN_SIZE = 16
    model_a = BiLSTMAttentionForecaster(n_features=5)
    assert model_a.bilstm.hidden_size == 16

    config.LSTM_HIDDEN_SIZE = 48
    model_b = BiLSTMAttentionForecaster(n_features=5)
    assert model_b.bilstm.hidden_size == 48

    config.LSTM_HIDDEN_SIZE = 64  # restore default


def test_sequence_dataset_picks_up_config_change_after_import():
    X = np.random.randn(50, 3).astype(np.float32)
    y = np.random.randn(50).astype(np.float32)

    config.SEQUENCE_LENGTH = 10
    ds_a = SequenceDataset(X, y)
    assert ds_a.seq_len == 10
    assert len(ds_a) == 50 - 10

    config.SEQUENCE_LENGTH = 20
    ds_b = SequenceDataset(X, y)
    assert ds_b.seq_len == 20
    assert len(ds_b) == 50 - 20

    config.SEQUENCE_LENGTH = 30  # restore default


def test_explicit_argument_still_overrides_config():
    """Explicit arguments must still win over config.* -- this fix should
    only change what happens when the caller passes nothing."""
    model = BiLSTMAttentionForecaster(n_features=5, hidden_size=12)
    assert model.bilstm.hidden_size == 12
