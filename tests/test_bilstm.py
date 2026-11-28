"""
Regression test locking in the LayerNorm(1) fix (see README changelog #2):
a univariate (n_features=1) BiLSTMAttentionForecaster must NOT zero out
its input. This was the root cause of Rolling Daily's ~99% error.

Run: pytest tests/test_bilstm.py -v
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from models.bilstm import BiLSTMAttentionForecaster


def test_univariate_input_norm_is_not_degenerate():
    """nn.LayerNorm(1) always outputs exactly 0 regardless of input --
    confirm the model does NOT use it when n_features == 1."""
    model = BiLSTMAttentionForecaster(
        n_features=1, hidden_size=8, num_layers=1,
        use_attention=False, use_batchnorm=False,
    )
    import torch.nn as nn
    assert isinstance(model.input_norm, nn.Identity), (
        "Univariate models must skip LayerNorm(1), which is mathematically "
        "degenerate (always outputs 0) -- see README changelog #2."
    )


def test_univariate_model_output_actually_varies_with_input():
    """End-to-end confirmation: distinctly different input sequences must
    produce distinctly different outputs. If LayerNorm(1) were still
    zeroing the input, every sequence would collapse to ~the same output."""
    torch.manual_seed(0)
    model = BiLSTMAttentionForecaster(
        n_features=1, hidden_size=8, num_layers=1,
        use_attention=False, use_batchnorm=False,
    )
    model.eval()

    seq_a = torch.full((1, 10, 1), 5.0)
    seq_b = torch.full((1, 10, 1), -5.0)

    with torch.no_grad():
        out_a = model(seq_a).item()
        out_b = model(seq_b).item()

    assert abs(out_a - out_b) > 1e-4, (
        "Model output did not change between very different inputs -- "
        "input signal is likely being zeroed out again."
    )


def test_multivariate_model_still_uses_layernorm():
    """Multivariate models (n_features > 1) should still use real
    LayerNorm -- this fix is scoped to the univariate case only."""
    model = BiLSTMAttentionForecaster(n_features=10)
    import torch.nn as nn
    assert isinstance(model.input_norm, nn.LayerNorm)
