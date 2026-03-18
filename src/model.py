"""
GNN-Ising model for nuclear binding energy (modular version).

Architecture
------------
1. GNN encoder  - message passing on graph to learn node representations.
2. Ising head   - maps each node representation to K Ising parameters c_k.
3. Energy layer - physics model computes BE from c and structure factors.

Works with both:
  - Nuclear chart graph (1 global graph, node = nucleus)
  - Shell-layer graph   (1 graph per nucleus, node = orbital, batched)
"""

import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.utils import scatter


class GNNIsing(torch.nn.Module):
    def __init__(
        self,
        in_dim: int,
        num_ising_factors: int,
        hidden_dim: int = 64,
        num_layers: int = 4,
        dropout: float = 0.1,
        mode: str = "mean_field",
    ):
        """
        Parameters
        ----------
        in_dim : input node feature dimension
        num_ising_factors : K, number of Ising parameters per node
        hidden_dim : GNN hidden dimension
        num_layers : number of GCN layers
        dropout : dropout rate
        mode : "mean_field" (single global graph) or "shell_layer" (batched per-nucleus graphs)
        """
        super().__init__()
        self.mode = mode

        # ── GNN encoder ──
        self.input_norm = torch.nn.BatchNorm1d(in_dim)
        self.input_proj = torch.nn.Linear(in_dim, hidden_dim)

        self.convs = torch.nn.ModuleList()
        self.norms = torch.nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
            self.norms.append(torch.nn.LayerNorm(hidden_dim))

        # ── Ising parameter head ──
        self.ising_head = torch.nn.Sequential(
            torch.nn.Linear(hidden_dim, hidden_dim),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden_dim, num_ising_factors),
        )

        self.dropout = dropout

    def forward(self, data):
        x = data.x
        s_ising = data.s_ising
        edge_index = data.edge_index

        # 1. GNN message passing
        h = self.input_norm(x)
        h = self.input_proj(h)
        h = F.silu(h)

        for conv, norm in zip(self.convs, self.norms):
            h_res = conv(h, edge_index)
            h_res = norm(h_res)
            h_res = F.silu(h_res)
            h_res = F.dropout(h_res, p=self.dropout, training=self.training)
            h = h + h_res

        # 2. Predict Ising parameters per node
        c = self.ising_head(h)

        # 3. Compute energy
        if self.mode == "mean_field":
            return self._energy_mean_field(c, s_ising, data)
        else:
            return self._energy_shell_layer(c, s_ising, data)

    def _energy_mean_field(self, c, s_ising, data):
        """Nuclear chart graph: node = nucleus, BE = A * sum(c * s)."""
        bea_pred = (c * s_ising).sum(dim=1)
        if hasattr(data, "a_vals"):
            be_pred = bea_pred * data.a_vals.float()
        else:
            be_pred = bea_pred
        return be_pred, c

    def _energy_shell_layer(self, c, s_ising, data):
        """
        Shell-layer graph: node = orbital, sum per-orbital energies
        to get per-nucleus BE.
        """
        per_orbital = (c * s_ising).sum(dim=1)  # energy per orbital node

        # Aggregate per-orbital energies to per-nucleus
        # data.batch contains the graph index for each node
        if hasattr(data, "batch") and data.batch is not None:
            be_pred = scatter(per_orbital, data.batch, dim=0, reduce="sum")
        else:
            # Single graph — sum all orbital energies
            be_pred = per_orbital.sum().unsqueeze(0)

        return be_pred, c
