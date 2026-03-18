"""
Nuclear chart graph builder.

Each measured nucleus (Z, N) becomes a single node with physics-inspired
features.  Edges connect nuclei that are close in (Z, N) space, capturing
local correlations in the nuclear chart.
"""

import torch
import numpy as np
import pandas as pd
from torch_geometric.data import Data

# Proton / neutron magic numbers (closed shells)
MAGIC_NUMBERS = [2, 8, 20, 28, 50, 82, 126]


def _nearest_magic_distance(x: int) -> int:
    """Minimum |x - m| over all magic numbers."""
    return min(abs(x - m) for m in MAGIC_NUMBERS)


def _valence_nucleons(x: int) -> int:
    """Number of nucleons above the last closed magic shell."""
    prev = 0
    for m in MAGIC_NUMBERS:
        if x <= m:
            return x - prev
        prev = m
    return x - MAGIC_NUMBERS[-1]


def _is_magic(x: int) -> float:
    """1.0 if x is a magic number, else 0.0."""
    return 1.0 if x in MAGIC_NUMBERS else 0.0


def build_nuclear_chart_graph(
    df: pd.DataFrame,
    target: str = "be_per_a",
    neighbor_dz: int = 2,
    neighbor_dn: int = 2,
) -> Data:
    """
    Build a single graph representing the nuclear chart.

    Parameters
    ----------
    df : DataFrame  – must contain columns Z, N, A, BEA_MeV, BE_MeV.
    target : str    – "be_per_a" (BE/A in MeV) or "be" (total BE in MeV).
    neighbor_dz, neighbor_dn : connectivity range in the (Z, N) plane.

    Returns
    -------
    torch_geometric.data.Data with:
        x            – node features  (num_nodes, F)
        edge_index   – COO edge list  (2, num_edges)
        edge_attr    – edge features   (num_edges, 3)
        y            – target values   (num_nodes,)
        z_vals, n_vals, a_vals – integer nuclear identifiers
    """
    node_features = []
    targets = []
    z_list, n_list, a_list = [], [], []

    for _, row in df.iterrows():
        Z = int(row["Z"])
        N = int(row["N"])
        A = Z + N
        Af = float(A)
        Zf = float(Z)
        Nf = float(N)

        # pairing delta
        if Z % 2 == 0 and N % 2 == 0:
            delta = 1.0
        elif Z % 2 == 1 and N % 2 == 1:
            delta = -1.0
        else:
            delta = 0.0

        # ── LDM terms (indices 0‑4) ──
        # The functional form depends on the target:
        #   BE/A = a_v - a_s*A^{-1/3} - a_c*Z(Z-1)/A^{4/3}
        #          - a_sym*(N-Z)^2/A^2 + a_p*delta/A^{3/2}
        #   BE   = a_v*A - a_s*A^{2/3} - a_c*Z(Z-1)/A^{1/3}
        #          - a_sym*(N-Z)^2/A   + a_p*delta*A^{1/2}
        if target == "be":
            ldm_vol  = Af
            ldm_surf = Af ** (2.0 / 3.0)
            ldm_coul = Zf * (Zf - 1.0) / (Af ** (1.0 / 3.0))
            ldm_sym  = (Nf - Zf) ** 2 / Af
            ldm_pair = delta * (Af ** 0.5)
        else:  # be_per_a
            ldm_vol  = 1.0
            ldm_surf = Af ** (-1.0 / 3.0)
            ldm_coul = Zf * (Zf - 1.0) / (Af ** (4.0 / 3.0))
            ldm_sym  = (Nf - Zf) ** 2 / (Af ** 2)
            ldm_pair = delta * Af ** (-1.5)

        # ── Additional physics features (indices 5+) ──
        z_frac = Zf / Af
        n_frac = Nf / Af
        a_third = Af ** (1.0 / 3.0)

        z_magic_dist = float(_nearest_magic_distance(Z))
        n_magic_dist = float(_nearest_magic_distance(N))
        z_valence    = float(_valence_nucleons(Z))
        n_valence    = float(_valence_nucleons(N))
        z_is_magic   = _is_magic(Z)
        n_is_magic   = _is_magic(N)

        z_even = float(Z % 2 == 0)
        n_even = float(N % 2 == 0)

        feat = [
            # 0‑4: LDM terms
            ldm_vol, ldm_surf, ldm_coul, ldm_sym, ldm_pair,
            # 5‑8: composition
            z_frac, n_frac, a_third, float(Af),
            # 9‑14: shell structure
            z_magic_dist, n_magic_dist,
            z_valence, n_valence,
            z_is_magic, n_is_magic,
            # 15‑16: parity
            z_even, n_even,
        ]
        node_features.append(feat)

        # ── Target value ──
        if target == "be":
            targets.append(row["BE_MeV"])
        else:
            targets.append(row["BEA_MeV"])

        z_list.append(Z)
        n_list.append(N)
        a_list.append(A)

    x = torch.tensor(node_features, dtype=torch.float)
    y = torch.tensor(targets, dtype=torch.float)

    # ── Edge construction ──
    zn_to_idx = {}
    zn_list = []
    for idx, (Z, N) in enumerate(zip(z_list, n_list)):
        zn_to_idx[(Z, N)] = idx
        zn_list.append((Z, N))

    src, dst, edge_attrs = [], [], []
    for idx, (Z, N) in enumerate(zn_list):
        for dz in range(-neighbor_dz, neighbor_dz + 1):
            for dn in range(-neighbor_dn, neighbor_dn + 1):
                if dz == 0 and dn == 0:
                    continue
                nb = (Z + dz, N + dn)
                if nb in zn_to_idx:
                    j = zn_to_idx[nb]
                    src.append(idx)
                    dst.append(j)
                    edge_attrs.append([
                        float(dz),
                        float(dn),
                        float(abs(dz) + abs(dn)),
                    ])

    edge_index = torch.tensor([src, dst], dtype=torch.long)
    edge_attr  = torch.tensor(edge_attrs, dtype=torch.float) if edge_attrs else torch.empty((0, 3), dtype=torch.float)

    graph = Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=y,
        z_vals=torch.tensor(z_list, dtype=torch.long),
        n_vals=torch.tensor(n_list, dtype=torch.long),
        a_vals=torch.tensor(a_list, dtype=torch.long),
    )
    graph.num_ldm_features = 5   # first 5 columns of x
    return graph
