import torch.nn as nn


class TextClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, dropout_prob=0.1):
        super(TextClassifier, self).__init__()
        self.embedding = nn.Embedding(input_dim, hidden_dim)
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)

        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout_prob)

        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout_prob)

        self.fc_out = nn.Linear(hidden_dim // 2, output_dim)

    def forward(self, x):
        embedded = self.embedding(x.long())
        _, (hidden, _) = self.lstm(embedded)

        out = self.relu1(self.fc1(hidden[-1]))
        out = self.dropout1(out)

        out = self.relu2(self.fc2(out))
        out = self.dropout2(out)

        out = self.fc_out(out)
        return out

    def hidden_representation(self, x):
        embedded = self.embedding(x.long())
        _, (hidden, _) = self.lstm(embedded)
        return hidden[-1]
