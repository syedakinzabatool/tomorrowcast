"""The multi-output LSTM architecture, shared between training/deep.py
(which trains it) and agents/model_registry.py (which re-loads a promoted
checkpoint for inference). Kept in one place so the class used to load a
state_dict can never drift from the class that produced it.
"""
from __future__ import annotations

import torch
from torch import nn


class LSTMForecaster(nn.Module):
    def __init__(self, n_features: int, hidden_size: int, num_layers: int, n_outputs: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, n_outputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, (h_n, _) = self.lstm(x)
        last = h_n[-1]  # (batch, hidden) -- final layer's final hidden state
        return self.head(self.drop(last))
