"""
GNN + Ising model for nuclear binding energy prediction.

Architecture
------------
1. **LDM baseline** – a linear layer that learns optimal Bethe-Weizsacker
   coefficients from 5 liquid-drop-model terms.
2. **GNN encoder** – several GCN message-passing layers that propagate
   information across the nuclear chart graph.
3. **Ising energy head** – decomposes the GNN correction into
   * h_i  (node self-energy, analogous to external field), and
   * J_ij (edge coupling energy, analogous to Ising interaction).

Final prediction:  BE/A = LDM(features) + h_i + mean_j(J_ij)
"""

import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class GNNIsing(torch.nn.Module):
    def __init__(
        self,
        in_dim: int,
        num_ldm_features: int = 5,
        hidden_dim: int = 64,
        num_layers: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_ldm_features = num_ldm_features

        # ── 1. Liquid-drop linear layer ──
        self.ldm_layer = torch.nn.Linear(num_ldm_features, 1, bias=True)

        # ── 2. GNN encoder ──
        self.input_norm = torch.nn.BatchNorm1d(in_dim)
        self.input_proj = torch.nn.Linear(in_dim, hidden_dim)

        self.convs = torch.nn.ModuleList()
        self.norms = torch.nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
            self.norms.append(torch.nn.LayerNorm(hidden_dim))

        # ── 3. Ising energy heads ──
        # h_i – node self-energy correction
        self.h_head = torch.nn.Sequential(
            torch.nn.Linear(hidden_dim, hidden_dim // 2),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden_dim // 2, 1),
        )

        # J_ij – edge coupling energy
        self.j_head = torch.nn.Sequential(
            torch.nn.Linear(hidden_dim * 2, hidden_dim),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden_dim, 1),
        )

        self.dropout = dropout

    # ------------------------------------------------------------------ #
    def forward(self, data):
        x, edge_index = data.x, data.edge_index

        # 1. LDM baseline (keeps physical interpretability)
        ldm_features = x[:, : self.num_ldm_features]
        be_ldm = self.ldm_layer(ldm_features)  # (N, 1)

        # 2. GNN message passing
        h = self.input_norm(x)
        h = self.input_proj(h)
        h = F.silu(h)

        for conv, norm in zip(self.convs, self.norms):
            h_res = conv(h, edge_index)
            h_res = norm(h_res)
            h_res = F.silu(h_res)
            h_res = F.dropout(h_res, p=self.dropout, training=self.training)
            h = h + h_res  # residual

        # 3. Ising decomposition
        #    h_i: per-node self-energy
        h_i = self.h_head(h)  # (N, 1)

        #    J_ij: per-edge coupling, aggregated per node
        if edge_index.numel() > 0:
            row, col = edge_index
            edge_h = torch.cat([h[row], h[col]], dim=1)
            j_ij = self.j_head(edge_h)  # (E, 1)

            # scatter-mean of J_ij → j_mean per node
            j_sum = torch.zeros(x.size(0), 1, device=x.device)
            j_sum.scatter_add_(0, row.unsqueeze(1).expand_as(j_ij), j_ij)
            count = torch.zeros(x.size(0), 1, device=x.device)
            count.scatter_add_(
                0, row.unsqueeze(1), torch.ones_like(j_ij)
            )
            j_mean = j_sum / count.clamp(min=1)
        else:
            j_mean = torch.zeros(x.size(0), 1, device=x.device)

        # 4. Total: LDM + Ising correction
        gnn_correction = h_i + j_mean
        be_pred = be_ldm + gnn_correction

        return be_pred.squeeze(-1)
