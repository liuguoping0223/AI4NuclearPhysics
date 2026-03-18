"""
GNN-Ising model for nuclear binding energy.

Physical picture
----------------
Each nucleus is an Ising system of A nucleons with spin (σ) and isospin (τ).
Under the mean-field approximation the binding energy is:

    BE(Z,N) = A · Σ_k  c_k(Z,N) · s_k(Z,N)

where s_k are 7 **per-nucleon** structure factors determined analytically
from (Z, N), c_k are 7 nucleus-dependent Ising parameters predicted by a
GNN, and A is the mass number.  Working per-nucleon keeps c_k on the natural
MeV scale (~1–20 MeV) regardless of nuclear mass.

Architecture
------------
1. GNN encoder  – message passing on the nuclear chart to learn
   nucleus-level representations that encode shell effects, deformation, etc.
2. Ising head   – maps each node representation to 7 Ising parameters c_k.
3. Ising energy – dot product  c · S  gives the predicted BE.
"""

import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

from .graph_builder import NUM_ISING_FACTORS


class GNNIsing(torch.nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()

        # ── GNN encoder ──
        self.input_norm = torch.nn.BatchNorm1d(in_dim)
        self.input_proj = torch.nn.Linear(in_dim, hidden_dim)

        self.convs = torch.nn.ModuleList()
        self.norms = torch.nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
            self.norms.append(torch.nn.LayerNorm(hidden_dim))

        # ── Ising parameter head ──
        # Outputs NUM_ISING_FACTORS (=7) parameters per nucleus:
        #   c1 (J_pp), c2 (J_nn), c3 (J_pn), c4 (h_p), c5 (h_n),
        #   c6 (spin-pair_p), c7 (spin-pair_n)
        self.ising_head = torch.nn.Sequential(
            torch.nn.Linear(hidden_dim, hidden_dim),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden_dim, NUM_ISING_FACTORS),
        )

        self.dropout = dropout

    def forward(self, data):
        x          = data.x           # (N, in_dim)  nuclear features
        s_ising    = data.s_ising      # (N, 7)       structure factors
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
            h = h + h_res  # residual connection

        # 2. Predict Ising parameters  c_k  for each nucleus
        c = self.ising_head(h)  # (N, 7)

        # 3. Per-nucleon Ising energy:  BE/A = Σ_k c_k · s_k
        bea_pred = (c * s_ising).sum(dim=1)  # (N,)  MeV/nucleon

        # 4. Scale to total BE if graph carries mass numbers
        if hasattr(data, "a_vals"):
            be_pred = bea_pred * data.a_vals.float()   # BE = A · (BE/A)
        else:
            be_pred = bea_pred

        return be_pred, c
