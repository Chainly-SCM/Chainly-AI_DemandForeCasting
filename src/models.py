import torch
import torch.nn as nn

class TimeSeriesLSTM(nn.Module):
    """LSTM model for multi-step time series forecasting (e.g., 7-day horizon)"""
    def __init__(self, input_size, hidden_size=128, num_layers=2, forecast_horizon=7):
        super(TimeSeriesLSTM, self).__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0
        )

        self.fc1 = nn.Linear(hidden_size, 64)
        self.fc2 = nn.Linear(64, 32)
        # Output 7 values (forecast_horizon) instead of 1
        self.fc3 = nn.Linear(32, forecast_horizon)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=0.2)

    def forward(self, x):
        # x shape: (batch, seq_len, features)
        lstm_out, _ = self.lstm(x)

        # Take last time step output
        last_output = lstm_out[:, -1, :]

        # Feed through dense layers
        x = self.relu(self.fc1(last_output))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.fc3(x)  # shape: (batch, horizon)

        return x


class TimeSeriesGRU(nn.Module):
    """GRU model for multi-step time series forecasting"""
    def __init__(self, input_size, hidden_size=128, num_layers=2, forecast_horizon=7):
        super(TimeSeriesGRU, self).__init__()

        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0
        )

        self.fc1 = nn.Linear(hidden_size, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, forecast_horizon)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=0.2)

    def forward(self, x):
        gru_out, _ = self.gru(x)
        last_output = gru_out[:, -1, :]

        x = self.relu(self.fc1(last_output))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.fc3(x)

        return x


class TimeSeriesCNNLSTM(nn.Module):
    """CNN-LSTM hybrid model for multi-step time series"""
    def __init__(self, input_size, hidden_size=128, forecast_horizon=7):
        super(TimeSeriesCNNLSTM, self).__init__()

        # 1D CNN to extract features
        self.conv1 = nn.Conv1d(in_channels=input_size, out_channels=64, kernel_size=3, padding='same')
        self.conv2 = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, padding='same')

        # LSTM to capture temporal dependencies
        self.lstm = nn.LSTM(input_size=128, hidden_size=hidden_size, num_layers=1, batch_first=True)

        # Dense layers
        self.fc1 = nn.Linear(hidden_size, 64)
        self.fc2 = nn.Linear(64, forecast_horizon)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=0.2)

    def forward(self, x):
        # x shape: (batch, seq_len, features)
        # Transpose for Conv1d: (batch, features, seq_len)
        x = x.transpose(1, 2)  # (batch, features, seq_len)

        # CNN layers
        x = self.relu(self.conv1(x))
        x = self.dropout(x)
        x = self.relu(self.conv2(x))

        # Transpose back for LSTM: (batch, seq_len, features)
        x = x.transpose(1, 2)  # (batch, seq_len, features)

        # LSTM layer
        lstm_out, _ = self.lstm(x)
        last_output = lstm_out[:, -1, :]

        # Dense layers
        x = self.relu(self.fc1(last_output))
        x = self.fc2(x)

        return x
