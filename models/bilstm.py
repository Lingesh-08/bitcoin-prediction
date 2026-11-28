"""
Shallow Bidirectional LSTM forecaster (paper Sections 3.2 / 4.2).

The paper describes:
  - bidirectional LSTM layers
  - multi-head attention mechanism
  - batch normalization
  - advanced regularization (dropout)
  - ~2.8M trainable parameters
  - trained with AdamW, differential learning rates, Smooth L1 loss,
    early stopping (converged at epoch 29/50)

This module implements exactly that stack. Parameter count will vary
slightly with input feature width; widen LSTM_HIDDEN_SIZE in config.py
to approach the paper's reported 2,847,463 parameters on your feature set.
"""

import torch
import torch.nn as nn
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class BiLSTMAttentionForecaster(nn.Module):
    def __init__(self, n_features: int,
                 hidden_size: int = None,
                 num_layers: int = None,
                 dropout: float = None,
                 attn_heads: int = None,
                 use_attention: bool = None,
                 use_batchnorm: bool = None):
        super().__init__()
        # NOTE: these were previously default-argument values like
        # `hidden_size: int = config.LSTM_HIDDEN_SIZE`. In Python, default
        # argument values are evaluated exactly ONCE, at import time --
        # not each time the function is called. That means code which
        # changes config.LSTM_HIDDEN_SIZE later (e.g. hyperparameter_search.py
        # trying different values per trial) had NO effect: every model
        # silently kept using whatever value config.py had at import time.
        # Using None as the default and resolving from config.* inside the
        # constructor body fixes this -- callers that don't pass a value
        # get the CURRENT config value, not a frozen one.
        hidden_size = config.LSTM_HIDDEN_SIZE if hidden_size is None else hidden_size
        num_layers = config.LSTM_NUM_LAYERS if num_layers is None else num_layers
        dropout = config.LSTM_DROPOUT if dropout is None else dropout
        attn_heads = config.ATTENTION_HEADS if attn_heads is None else attn_heads
        use_attention = config.USE_ATTENTION if use_attention is None else use_attention
        use_batchnorm = config.USE_BATCHNORM if use_batchnorm is None else use_batchnorm

        self.use_attention = use_attention
        self.use_batchnorm = use_batchnorm

        # NOTE: nn.LayerNorm(1) is degenerate -- normalizing across a
        # single-element feature dimension always yields exactly 0
        # regardless of the input value (mean == the value itself, so
        # x - mean == 0). For univariate inputs (n_features == 1, as used
        # by the Rolling Daily track), that would silently zero out all
        # input signal before it ever reaches the LSTM. Use Identity in
        # that case; LayerNorm is only meaningful across >1 features.
        self.input_norm = nn.LayerNorm(n_features) if n_features > 1 else nn.Identity()

        self.bilstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        bilstm_out_dim = hidden_size * 2  # forward || backward concat, Eq.(7)

        if use_attention:
            self.attention = nn.MultiheadAttention(
                embed_dim=bilstm_out_dim,
                num_heads=attn_heads,
                dropout=dropout,
                batch_first=True,
            )

        if use_batchnorm:
            self.batchnorm = nn.BatchNorm1d(bilstm_out_dim)

        self.dropout = nn.Dropout(dropout)

        self.head = nn.Sequential(
            nn.Linear(bilstm_out_dim, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, x):
        # x: (batch, seq_len, n_features)
        x = self.input_norm(x)
        seq_out, _ = self.bilstm(x)  # (batch, seq_len, 2*hidden)

        if self.use_attention:
            attn_out, _ = self.attention(seq_out, seq_out, seq_out)
            seq_out = seq_out + attn_out  # residual

        last = seq_out[:, -1, :]  # final time step representation

        if self.use_batchnorm and last.shape[0] > 1:
            last = self.batchnorm(last)

        last = self.dropout(last)
        out = self.head(last)
        return out.squeeze(-1)

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_optimizer(model: BiLSTMAttentionForecaster):
    """
    AdamW with differential learning rates: LSTM backbone gets the
    lower end of the range, the prediction head gets the higher end
    (paper: 'differential learning rates', 0.0005-0.001).
    """
    backbone_params = list(model.bilstm.parameters())
    if model.use_attention:
        backbone_params += list(model.attention.parameters())
    head_params = list(model.head.parameters())

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": config.LR_MIN},
            {"params": head_params, "lr": config.LR_MAX},
        ],
        weight_decay=config.WEIGHT_DECAY,
    )
    return optimizer


if __name__ == "__main__":
    m = BiLSTMAttentionForecaster(n_features=72)
    print(f"Trainable parameters: {m.count_parameters():,}")
    x = torch.randn(4, config.SEQUENCE_LENGTH, 72)
    y = m(x)
    print("Output shape:", y.shape)
