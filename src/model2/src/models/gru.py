import torch
from torch import nn

class GRUClassifier(nn.Module):
    def __init__(self, input_size=18, hidden_size=64, num_layers=2,
                 dropout=0.2, bidirectional=False):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional
        )
        directions = 2 if bidirectional else 1
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * directions, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1)
        )

    def forward(self, x):
        # x: [batch, time, features]. Hidden state defaults to zero for each sample.
        output, _ = self.gru(x)
        return self.classifier(output[:, -1, :]).squeeze(-1)
