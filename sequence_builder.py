"""
Builds fixed-length rolling sequences for the BiLSTM
(Algorithm 1, Step 1.2: S_t = [X_{t-L+1}, ..., X_t]).
"""

import numpy as np
import torch
from torch.utils.data import Dataset
import config


class SequenceDataset(Dataset):
    def __init__(self, feature_matrix: np.ndarray, targets: np.ndarray, seq_len: int = None):
        # See models/bilstm.py's constructor for why this is `None` instead
        # of `= config.SEQUENCE_LENGTH` directly -- default argument values
        # are frozen at import time in Python, so that pattern silently
        # ignores later changes to config.SEQUENCE_LENGTH.
        seq_len = config.SEQUENCE_LENGTH if seq_len is None else seq_len
        self.seq_len = seq_len
        self.X, self.y, self.idx = [], [], []
        for t in range(seq_len, len(feature_matrix)):
            self.X.append(feature_matrix[t - seq_len:t])
            self.y.append(targets[t])
            self.idx.append(t)
        self.X = np.array(self.X, dtype=np.float32)
        self.y = np.array(self.y, dtype=np.float32)
        self.idx = np.array(self.idx, dtype=np.int64)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return torch.from_numpy(self.X[i]), torch.tensor(self.y[i]), self.idx[i]
