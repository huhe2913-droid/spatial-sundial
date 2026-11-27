"""Latest spatial-sundial: historical GCN-GRU, equal-weight features, trainable static graph."""
import math
import json
import torch
from torch import nn

ARCHITECTURE = "spatial-sundial-ungated-v1"
# Legacy identifier belongs to the same ungated architecture; checkpoints contain state dictionaries.
LEGACY_ARCHITECTURE = "sundial-gcn-ungated-v1"

def ensure_architecture(folder):
    """Prevent old predictions/checkpoints from being reused as the new model."""
    path = folder / 'architecture.json'
    if path.exists():
        if json.loads(path.read_text()).get('architecture') not in (ARCHITECTURE, LEGACY_ARCHITECTURE):
            raise ValueError('spatial-sundial模型版本不同，请使用新的输出目录。')
        return
    if (folder / 'predictions.csv').exists() or any(folder.rglob('*.pt')):
        raise ValueError('该目录含未标识的旧spatial-sundial结果，请使用新的输出目录。')
    folder.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({'architecture': ARCHITECTURE, 'fusion': '0.5*time+0.5*space'}, indent=2))

class SpatialSundial(nn.Module):

    def __init__(self, data):
        super().__init__()
        self.register_buffer('adj', data.adjacency)
        H = data.config['horizon']
        N = data.N
        self.gcn1 = nn.Linear(1, 32)
        self.gcn2 = nn.Linear(32, 32)
        self.dropout = nn.Dropout(0.1)
        self.gru = nn.GRU(32, 32, batch_first=True)
        self.time_projection = nn.Sequential(nn.Linear(768, 64), nn.ReLU(), nn.LayerNorm(64))
        self.space_projection = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.LayerNorm(64))
        # Preserve the published seed42 initialization stream for common layers.
        # These random draws create no parameters or fusion module.
        torch.empty(64, 128).uniform_()
        torch.empty(64).uniform_()
        self.head = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, H))
        self.node_source = nn.Parameter(torch.randn(N, 10) * 0.1)
        self.node_target = nn.Parameter(torch.randn(10, N) * 0.1)
        self.graph_logit = nn.Parameter(torch.tensor(math.log(0.1 / 0.9)))

    def forward(self, x, t):
        learned = torch.softmax(torch.relu(self.node_source @ self.node_target), -1)
        weight = torch.sigmoid(self.graph_logit)
        adj = (1 - weight) * self.adj + weight * learned
        x = torch.relu(adj @ self.gcn1(x[:, :, :, None]))
        x = torch.relu(adj @ self.gcn2(self.dropout(x)))
        B, L, N, C = x.shape
        _, h = self.gru(x.permute(0, 2, 1, 3).reshape(B * N, L, C))
        s = self.space_projection(h[-1].reshape(B, N, 32))
        t = self.time_projection(t)
        return self.head(0.5 * t + 0.5 * s)
