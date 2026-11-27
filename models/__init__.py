import torch
from torch import nn
from torch.nn import functional as F

class GCNLayer(nn.Module):
    """基础GCN层"""

    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.bn = nn.BatchNorm1d(out_features)

    def forward(self, x, adj):
        x = self.linear(x)
        x = torch.matmul(adj, x)
        batch_size, num_nodes, features = x.shape
        x = x.permute(0, 2, 1)
        x = self.bn(x)
        x = x.permute(0, 2, 1)
        return F.relu(x)

class SpatialGCN(nn.Module):
    """空间特征提取GCN"""

    def __init__(self, in_features=1, hidden_dim=64, out_features=32):
        super().__init__()
        self.gcn1 = GCNLayer(in_features, hidden_dim)
        self.gcn2 = GCNLayer(hidden_dim, out_features)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x, adj):
        x = self.gcn1(x, adj)
        x = self.dropout(x)
        x = self.gcn2(x, adj)
        return x

class TemporalLSTM(nn.Module):
    """时间特征提取LSTM"""

    def __init__(self, input_dim=1, hidden_dim=64, num_layers=2, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_dim, hidden_size=hidden_dim, num_layers=num_layers, batch_first=True, dropout=dropout if num_layers > 1 else 0, bidirectional=False)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, 32)

    def forward(self, x):
        lstm_out, (hn, cn) = self.lstm(x)
        time_feat = lstm_out[:, -1, :]
        time_feat = self.dropout(time_feat)
        time_feat = F.relu(self.fc(time_feat))
        return time_feat

class GCN_LSTM_Model(nn.Module):
    """GCN-LSTM 时空融合模型"""

    def __init__(self, adj_matrix, input_dim=1, hidden_dim=64, forecast_length=3):
        super().__init__()
        self.spatial_gcn = SpatialGCN(in_features=1, hidden_dim=hidden_dim, out_features=32)
        self.temporal_lstm = TemporalLSTM(input_dim=input_dim, hidden_dim=hidden_dim)
        self.fusion = nn.Sequential(nn.Linear(32 + 32, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, forecast_length))
        self.register_buffer('adj_matrix', adj_matrix)

    def forward(self, lookback, spatial_features, station_idx):
        time_input = lookback.unsqueeze(-1)
        time_feat = self.temporal_lstm(time_input)
        spatial_input = spatial_features.unsqueeze(-1)
        spatial_feat_all = self.spatial_gcn(spatial_input, self.adj_matrix)
        batch_size = lookback.shape[0]
        spatial_feat = spatial_feat_all[range(batch_size), station_idx, :]
        combined_feat = torch.cat([time_feat, spatial_feat], dim=1)
        pred = self.fusion(combined_feat)
        return pred

def time_head():
    return nn.Sequential(nn.Linear(768,128), nn.ReLU(), nn.Dropout(.2),
                         nn.Linear(128,64), nn.ReLU(), nn.Dropout(.2), nn.Linear(64,3))

def idw_head():
    return nn.Sequential(nn.Linear(769,128), nn.ReLU(), nn.Dropout(.3),
                         nn.Linear(128,64), nn.ReLU(), nn.Dropout(.2), nn.Linear(64,3))

from .spatial_sundial import SpatialSundial
from .lstm import TimeSeriesLSTM
