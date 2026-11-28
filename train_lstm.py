"""
Trains the shallow BiLSTM (+ attention) forecaster with:
  - AdamW, differential learning rates
  - Smooth L1 (Huber) loss
  - Early stopping on validation loss
matching paper Table 2.
"""

import numpy as np
import torch
from torch.utils.data import DataLoader

import config
from models.bilstm import BiLSTMAttentionForecaster, build_optimizer
from sequence_builder import SequenceDataset


def train_bilstm(X_train, y_train, X_val, y_val, n_features: int, verbose=True):
    torch.manual_seed(config.RANDOM_SEED)

    train_ds = SequenceDataset(X_train, y_train)
    val_ds = SequenceDataset(X_val, y_val)

    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=config.BATCH_SIZE, shuffle=False)

    model = BiLSTMAttentionForecaster(n_features=n_features)
    optimizer = build_optimizer(model)
    criterion = torch.nn.SmoothL1Loss(beta=config.LOSS_BETA)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    best_val_loss = float("inf")
    best_state = None
    patience_counter = 0
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(1, config.MAX_EPOCHS + 1):
        model.train()
        train_losses = []
        for xb, yb, _ in train_loader:
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb, _ in val_loader:
                pred = model(xb)
                val_losses.append(criterion(pred, yb).item())

        train_loss = float(np.mean(train_losses))
        val_loss = float(np.mean(val_losses)) if val_losses else train_loss
        scheduler.step(val_loss)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if verbose:
            print(f"Epoch {epoch:02d}/{config.MAX_EPOCHS} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= config.EARLY_STOPPING_PATIENCE:
                if verbose:
                    print(f"Early stopping at epoch {epoch} (best val_loss={best_val_loss:.4f})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, history, best_val_loss


def predict(model, X, seq_len=None):
    """Run inference over a feature matrix, returning predictions aligned
    to sequence end indices (first `seq_len` rows have no prediction)."""
    # `seq_len` was previously a stale default (`=config.SEQUENCE_LENGTH`,
    # frozen at import time -- see SequenceDataset's docstring) AND was
    # never actually forwarded to SequenceDataset below, so passing a
    # custom seq_len here silently did nothing either way. Both are fixed:
    # resolve from config at call time, and forward it explicitly.
    seq_len = config.SEQUENCE_LENGTH if seq_len is None else seq_len
    model.eval()
    ds = SequenceDataset(X, np.zeros(len(X)), seq_len=seq_len)  # dummy targets
    loader = DataLoader(ds, batch_size=config.BATCH_SIZE, shuffle=False)
    preds, idxs = [], []
    with torch.no_grad():
        for xb, _, idx in loader:
            out = model(xb)
            preds.append(out.numpy())
            idxs.append(idx.numpy())
    return np.concatenate(idxs), np.concatenate(preds)
