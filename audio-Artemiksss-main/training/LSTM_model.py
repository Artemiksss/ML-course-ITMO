import torch
from torch import nn


class LSTMModel(nn.Module):
    def __init__(self, input_size=128, hidden_size=256, num_layers=2, num_classes=5, dropout=0.5):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_size, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor):
        x = x.permute(0, 2, 1)
        h_lstm, _ = self.lstm(x)
        out = self.dropout(h_lstm[:, -1, :])
        out = self.fc(out)
        return out, out