
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GraphSAGE
 
 
class GatedSTGNN(nn.Module):
    def __init__(self, in_ch, hidden=64, dropout=0.15):
        super().__init__()
        self.sage1  = GraphSAGE(in_ch, hidden, num_layers=1)
        self.sage2  = GraphSAGE(hidden, hidden, num_layers=1)
        self.gru    = nn.GRU(hidden, hidden, batch_first=True)
        self.gate_z = nn.Linear(hidden * 2, hidden)
        self.gate_h = nn.Linear(hidden * 2, hidden)
        self.fc1    = nn.Linear(hidden, hidden)
        self.fc2    = nn.Linear(hidden, 2)
        self.drop   = dropout
 
    def forward(self, x, edge_index):
        seq = []
        for t in range(x.shape[1]):
            h = F.relu(self.sage1(x[:, t, :], edge_index))
            h = F.dropout(h, p=self.drop, training=self.training)
            h = F.relu(self.sage2(h, edge_index))
            seq.append(h)
        h_seq = torch.stack(seq, dim=1)
        _, h_final = self.gru(h_seq)
        h_last = seq[-1]
        h_temp = h_final.squeeze(0)
        cat   = torch.cat([h_last, h_temp], dim=1)
        z     = torch.sigmoid(self.gate_z(cat))
        h_til = torch.tanh(self.gate_h(cat))
        h_out = z * h_til + (1 - z) * h_last
        out   = F.relu(self.fc1(h_out))
        out   = F.dropout(out, p=self.drop, training=self.training)
        return self.fc2(out)