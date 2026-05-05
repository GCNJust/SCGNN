import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv, GATConv, APPNP, GINConv, SAGEConv
from torch_geometric.utils import remove_self_loops
import torch.nn.functional as F



class GNN(nn.Module):
    def __init__(self, in_channels, hid_channels, out_channels, name, dropout):
        super(GNN, self).__init__()
        self.name = name
        self.layers = nn.ModuleList()
        if name == 'APPNP':
            self.layers.append(nn.Linear(in_features=in_channels, out_features=hid_channels))
            self.layers.append(nn.ReLU())
            self.layers.append(nn.Dropout(dropout))
            self.layers.append(nn.Linear(in_features=hid_channels, out_features=out_channels))
            self.layers.append(APPNP(alpha=0.1, K=2, add_self_loops=True))
        elif name == 'GCN':
            self.layers.append(GCNConv(in_channels=in_channels, out_channels=hid_channels, add_self_loops=True))
            self.layers.append(nn.ReLU())
            self.layers.append(nn.Dropout(dropout))
            self.layers.append(GCNConv(in_channels=hid_channels, out_channels=out_channels, add_self_loops=True))
        elif name == 'GAT':
            self.layers.append(GATConv(in_channels, hid_channels, heads=8, add_self_loops=True))
            self.layers.append(nn.ReLU())
            self.layers.append(nn.Dropout(dropout))
            self.layers.append(GATConv(hid_channels * 8, out_channels, heads=1, add_self_loops=True))
        elif name == 'MLP':
            self.layers.append(nn.Linear(in_features=in_channels, out_features=hid_channels))
            self.layers.append(nn.ReLU())
            self.layers.append(nn.Dropout(dropout))
            self.layers.append(nn.Linear(in_features=hid_channels, out_features=out_channels))
        elif name == 'SAGE':
            self.layers.append(SAGEConv(in_channels, hid_channels, aggr='mean', normalize=True))
            self.layers.append(nn.ReLU())
            self.layers.append(nn.Dropout(dropout))
            self.layers.append(SAGEConv(hid_channels, out_channels, aggr='mean', normalize=True))
        elif name == 'GIN':
            mlp1 = nn.Sequential(
                nn.Linear(in_channels, hid_channels),
                nn.BatchNorm1d(hid_channels),
                nn.ReLU(),
                nn.Linear(hid_channels, hid_channels),
                nn.ReLU()
            )
            self.layers.append(GINConv(mlp1, train_eps=True))
            mlp2 = nn.Sequential(
                nn.Linear(hid_channels, hid_channels),
                nn.BatchNorm1d(hid_channels),
                nn.ReLU(),
                nn.Linear(hid_channels, out_channels)
            )
            self.layers.append(GINConv(mlp2, train_eps=True))
        elif name == 'H2GCN':
            self.layers.append(nn.Linear(in_features=in_channels * 3, out_features=hid_channels))
            self.layers.append(nn.ReLU())
            self.layers.append(nn.Dropout(dropout))
            self.layers.append(nn.Linear(in_features=hid_channels, out_features=out_channels))

    def forward(self, x, edge_index):
        if self.name == 'H2GCN':
            edge_index, _ = remove_self_loops(edge_index)
            adj = torch.zeros((x.shape[0], x.shape[0]), device='cuda')
            src, dst = edge_index
            adj[dst, src] = 1.0
            h1 = adj @ x
            h2 = adj @ h1
            x = torch.cat([x, h1, h2], dim=1)
            for _, layer in enumerate(self.layers):
                x = layer(x)
            return x

        for _, layer in enumerate(self.layers):
            if isinstance(layer, (GINConv, GCNConv, GATConv, APPNP, SAGEConv)):
                x = layer(x, edge_index)
            else:
                x = layer(x)
        return x


class LogitsMix(nn.Module):
    def __init__(self, input_dim):
        super(LogitsMix, self).__init__()
        self.layer = nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),
            nn.LayerNorm(input_dim // 2),
            nn.LeakyReLU(0.1),
            nn.Linear(input_dim // 2, 1),
        )

    def forward(self, logits, bridging_logits):
        bridging_logits2 = bridging_logits[:logits.size(0), :]
        stack_logits = torch.stack([logits, bridging_logits2])
        weights_logits = self.layer(stack_logits)
        weights = F.softmax(weights_logits, dim=0)
        fused_logits = (weights * stack_logits).sum(0)
        return fused_logits


class Model(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, dropout, flag, mode):
        super(Model, self).__init__()
        self.mode = mode
        self.GNN = GNN(input_dim, hidden_dim, output_dim, flag, dropout)
        self.logitsMix = LogitsMix(output_dim)

    def forward(self, aug_data):
        if self.mode in ['o', 'p']:
            logits = self.GNN(aug_data.x, aug_data.edge_index)
        elif self.mode in ['m', 'mp']:
            vx = aug_data.x[:aug_data.len_vx]
            ve = aug_data.edge_index[:,:aug_data.len_ve]
            logits = self.GNN(vx, ve)
        pred = F.log_softmax(logits, dim=1)
        if self.mode in ['m', 'mp']:
            bridging_logits = self.GNN(aug_data.x, aug_data.edge_index)
            anchor_pred =  F.log_softmax(bridging_logits, dim=1)
            fused_logits = self.logitsMix(logits, bridging_logits)
            fused_pred =  F.log_softmax(fused_logits, dim=1)
            return pred, fused_pred, anchor_pred
        else:
            return pred, pred, pred

