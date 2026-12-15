"""MLP baseline, 1D-CNN, LSTM, GRU. All take [B, L, C] and return [B, n_classes] logits."""
import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, c_in, n_classes=6, length=128, hidden=256, p=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(length * c_in, hidden), nn.ReLU(), nn.Dropout(p),
            nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(p),
            nn.Linear(hidden // 2, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def _conv(c_in, c_out, k):
    return nn.Sequential(nn.Conv1d(c_in, c_out, k, padding=k // 2), nn.BatchNorm1d(c_out), nn.ReLU())


class CNN1D(nn.Module):
    def __init__(self, c_in, n_classes=6, width=64, p=0.3):
        super().__init__()
        self.features = nn.Sequential(
            _conv(c_in, width, 7), _conv(width, width, 5), nn.MaxPool1d(2),
            _conv(width, 2 * width, 5), _conv(2 * width, 2 * width, 3), nn.MaxPool1d(2),
            _conv(2 * width, 2 * width, 3),
        )
        self.head = nn.Sequential(nn.Dropout(p), nn.Linear(2 * width, n_classes))

    def forward(self, x):
        h = self.features(x.transpose(1, 2))  # [B, C, L]
        return self.head(h.mean(-1))


class RNN(nn.Module):
    def __init__(self, c_in, n_classes=6, cell="lstm", hidden=128, layers=2, p=0.3):
        super().__init__()
        rnn = nn.LSTM if cell == "lstm" else nn.GRU
        self.rnn = rnn(c_in, hidden, num_layers=layers, batch_first=True, dropout=p)
        self.head = nn.Sequential(nn.Dropout(p), nn.Linear(hidden, n_classes))

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1])


def build(name, c_in, n_classes=6, length=128):
    if name == "MLP":
        return MLP(c_in, n_classes, length=length)
    if name == "CNN":
        return CNN1D(c_in, n_classes)
    if name == "LSTM":
        return RNN(c_in, n_classes, "lstm")
    if name == "GRU":
        return RNN(c_in, n_classes, "gru")
    raise ValueError(name)


def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
