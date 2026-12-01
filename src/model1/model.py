import torch.nn as nn


class RiskGRU(nn.Module):
    """(B, T, 16) -> (B,) logit. The GRU hidden state is the model's memory.
    Unidirectional on purpose: it only looks at the past, so it can run in real time."""

    def __init__(self, n_in=16, hidden=64, n_layers=1, dropout=0.2):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(n_in, 32), nn.ReLU())
        self.gru = nn.GRU(32, hidden, n_layers, batch_first=True,
                          dropout=dropout if n_layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 32),
                                  nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x, h=None, return_state=False):
        z, h = self.gru(self.inp(x), h)
        logit = self.head(z[:, -1]).squeeze(-1)
        return (logit, h) if return_state else logit
