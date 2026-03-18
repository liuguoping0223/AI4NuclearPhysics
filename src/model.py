"""
GNN-Ising model for nuclear binding energy (modular version).

Two modes of operation:

1. **mean_field** (nuclear chart graph):
   GNN predicts 7 Ising parameters c_k per nucleus.
   BE = A * sum_k c_k * s_k  (static energy decomposition).

2. **shell_layer** (per-nucleus orbital graph, with Ising dynamics):
   GNN predicts per-orbital field h_i and per-edge coupling J_ij.
   Mean-field Ising relaxation finds equilibrium spin orientations m_i.
   BE = -E_ising = sum h_i*m_i + (1/2)*sum J_ij*m_i*m_j.
   This is a true Ising model — the system evolves to its ground state.
"""

import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.utils import scatter

from .ising_solver import MeanFieldIsingSolver


class GNNIsing(torch.nn.Module):
    def __init__(
        self,
        in_dim: int,
        num_ising_factors: int = 7,
        hidden_dim: int = 64,
        num_layers: int = 4,
        dropout: float = 0.1,
        mode: str = "mean_field",
        edge_feat_dim: int = 0,
        ising_solver_cfg: dict = None,
    ):
        """
        Parameters
        ----------
        in_dim : input node feature dimension
        num_ising_factors : K Ising parameters per node (mean_field mode only)
        hidden_dim : GNN hidden dimension
        num_layers : number of GCN layers
        dropout : dropout rate
        mode : "mean_field" or "shell_layer"
        edge_feat_dim : edge feature dimension (for J_ij prediction in shell_layer)
        ising_solver_cfg : config dict for MeanFieldIsingSolver (shell_layer only)
        """
        super().__init__()
        self.mode = mode
        self.hidden_dim = hidden_dim
        self.dropout = dropout

        # ── GNN encoder ──
        self.input_norm = torch.nn.BatchNorm1d(in_dim)
        self.input_proj = torch.nn.Linear(in_dim, hidden_dim)

        self.convs = torch.nn.ModuleList()
        self.norms = torch.nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
            self.norms.append(torch.nn.LayerNorm(hidden_dim))

        if mode == "mean_field":
            # Static c·s decomposition
            self.ising_head = torch.nn.Sequential(
                torch.nn.Linear(hidden_dim, hidden_dim),
                torch.nn.SiLU(),
                torch.nn.Linear(hidden_dim, num_ising_factors),
            )
        else:
            # ── h_i head: per-orbital external field ──
            self.h_head = torch.nn.Sequential(
                torch.nn.Linear(hidden_dim, hidden_dim),
                torch.nn.SiLU(),
                torch.nn.Linear(hidden_dim, 1),
            )
            # ── J_ij head: per-edge coupling strength ──
            # Input: (src_emb || dst_emb || edge_attr)
            j_input_dim = 2 * hidden_dim + edge_feat_dim
            self.j_head = torch.nn.Sequential(
                torch.nn.Linear(j_input_dim, hidden_dim),
                torch.nn.SiLU(),
                torch.nn.Linear(hidden_dim, 1),
            )
            # ── Ising solver ──
            solver_cfg = ising_solver_cfg or {}
            self.ising_solver = MeanFieldIsingSolver(
                num_iterations=solver_cfg.get("num_iterations", 30),
                learnable_beta=solver_cfg.get("learnable_beta", True),
                init_beta=solver_cfg.get("init_beta", 1.0),
                damping=solver_cfg.get("damping", 0.3),
            )

    def _encode(self, data):
        """GNN message passing -> node embeddings."""
        x = data.x
        edge_index = data.edge_index

        h = self.input_norm(x)
        h = self.input_proj(h)
        h = F.silu(h)

        for conv, norm in zip(self.convs, self.norms):
            h_res = conv(h, edge_index)
            h_res = norm(h_res)
            h_res = F.silu(h_res)
            h_res = F.dropout(h_res, p=self.dropout, training=self.training)
            h = h + h_res

        return h  # (N, hidden_dim)

    def forward(self, data):
        node_emb = self._encode(data)

        if self.mode == "mean_field":
            return self._forward_mean_field(node_emb, data)
        else:
            return self._forward_shell_layer(node_emb, data)

    def _forward_mean_field(self, node_emb, data):
        """Static c·s energy decomposition (unchanged from before)."""
        c = self.ising_head(node_emb)
        s_ising = data.s_ising

        bea_pred = (c * s_ising).sum(dim=1)
        if hasattr(data, "a_vals"):
            be_pred = bea_pred * data.a_vals.float()
        else:
            be_pred = bea_pred
        return be_pred, c

    def _forward_shell_layer(self, node_emb, data):
        """
        True Ising dynamics: predict h_i and J_ij, run mean-field
        relaxation to find equilibrium spin orientations, compute energy.
        """
        edge_index = data.edge_index
        src, dst = edge_index

        # Predict per-orbital field h_i
        h_i = self.h_head(node_emb).squeeze(-1)  # (N,)

        # Predict per-edge coupling J_ij
        edge_repr = [node_emb[src], node_emb[dst]]
        if hasattr(data, "edge_attr") and data.edge_attr is not None:
            edge_repr.append(data.edge_attr)
        edge_repr = torch.cat(edge_repr, dim=-1)  # (E, 2*H + edge_feat)
        J_ij = self.j_head(edge_repr).squeeze(-1)  # (E,)

        # Run Ising relaxation
        batch = data.batch if hasattr(data, "batch") else None
        m, energy = self.ising_solver(h_i, J_ij, edge_index, batch)

        # BE = -E_ising (Ising ground state energy is negative, BE is positive)
        be_pred = -energy

        return be_pred, {"h": h_i, "J": J_ij, "m": m, "beta": self.ising_solver.beta}
