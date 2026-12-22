"""Binary classifiers return logits. Both arms share the same feedforward design."""
import torch
from torch import nn


def block(inputs, width, dropout):
    return nn.Sequential(nn.Linear(inputs, width), nn.ReLU(), nn.Dropout(dropout))


class MLP(nn.Module):
    def __init__(self, inputs, tabular=16, combined=16, dropout=.2, extra=0):
        super().__init__()
        self.context = block(inputs, tabular, dropout)
        self.head = nn.Sequential(block(tabular + extra, combined, dropout), nn.Linear(combined, 1))

    def forward(self, x, events, lengths):
        return self.head(self.context(x)).squeeze(-1)


class GRU(MLP):
    def __init__(self, inputs, channels, hidden=16, layers=1, **kwargs):
        super().__init__(inputs, extra=hidden, **kwargs)
        self.gru = nn.GRU(channels, hidden, num_layers=layers, batch_first=True)

    def forward(self, x, events, lengths):
        # Unidirectional recurrence. Later padding cannot alter the last real output.
        states, _ = self.gru(events)
        final = states[torch.arange(len(x), device=x.device), lengths - 1]
        return self.head(torch.cat([self.context(x), final], dim=1)).squeeze(-1)
