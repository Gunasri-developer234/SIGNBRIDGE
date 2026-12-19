import torch
import torch.nn as nn


class TemporalGRUClassifier(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_classes: int,
        dropout: float,
    ):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size * 4, num_classes)

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        output, _ = self.gru(sequence)
        summary = torch.cat(
            (output.mean(dim=1), output.amax(dim=1)),
            dim=1,
        )
        return self.classifier(self.dropout(summary))


class TemporalStatisticsClassifier(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_classes: int,
        dropout: float,
    ):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size * 3, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        mean = sequence.mean(dim=1)
        standard_deviation = sequence.std(dim=1, unbiased=False)
        motion = (
            sequence[:, 1:] - sequence[:, :-1]
        ).abs().mean(dim=1)
        return self.network(torch.cat((mean, standard_deviation, motion), dim=1))


class CSLRTBiLSTMClassifier(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int,
        num_classes: int,
        dropout: float,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        _, (hidden, _) = self.lstm(sequence)
        summary = torch.cat((hidden[-2], hidden[-1]), dim=1)
        return self.fc(self.dropout(summary))
