"""
Nuclear chart graph builder (global graph on the Z-N plane).

Every measured nucleus is one node.  Edges connect neighbours within
|dZ| <= neighbor_dz and |dN| <= neighbor_dn on the nuclear chart.

This builder works with ANY PhysicsModel — it just calls
``physics.structure_factors(Z, N)`` to populate each node.
"""

import torch
import pandas as pd
from torch_geometric.data import Data

from ..physics.base import PhysicsModel
from .base import GraphBuilder

MAGIC_NUMBERS = [2, 8, 20, 28, 50, 82, 126]


# ------------------------------------------------------------------ #
# helpers for node features
# ------------------------------------------------------------------ #
def _nearest_magic_distance(x: int) -> int:
    return min(abs(x - m) for m in MAGIC_NUMBERS)


def _valence_nucleons(x: int) -> int:
    prev = 0
    for m in MAGIC_NUMBERS:
        if x <= m:
            return x - prev
        prev = m
    return x - MAGIC_NUMBERS[-1]


def _is_magic(x: int) -> float:
    return 1.0 if x in MAGIC_NUMBERS else 0.0


def nuclear_features(Z: int, N: int) -> list[float]:
    """
    Physics-informed features that help the GNN predict
    nucleus-dependent Ising parameters.
    """
    A = Z + N
    Af, Zf, Nf = float(A), float(Z), float(N)

    return [
        Zf, Nf, Af,                                        # 0-2
        Zf / Af, Nf / Af, (Nf - Zf) / Af, Af ** (1 / 3),  # 3-6
        float(_nearest_magic_distance(Z)),                  # 7
        float(_nearest_magic_distance(N)),                  # 8
        float(_valence_nucleons(Z)),                        # 9
        float(_valence_nucleons(N)),                        # 10
        _is_magic(Z), _is_magic(N),                         # 11-12
        float(Z % 2 == 0), float(N % 2 == 0),              # 13-14
    ]


NUM_NODE_FEATURES = 15


class NuclearChartBuilder(GraphBuilder):
    """Build one global graph on the nuclear chart (Z-N plane)."""

    def build(
        self,
        df: pd.DataFrame,
        physics: PhysicsModel,
        target: str = "be",
        *,
        neighbor_dz: int = 2,
        neighbor_dn: int = 2,
        **kwargs,
    ) -> Data:
        feat_list, sf_list, target_list = [], [], []
        z_list, n_list, a_list = [], [], []

        for _, row in df.iterrows():
            Z, N = int(row["Z"]), int(row["N"])
            feat_list.append(nuclear_features(Z, N))
            sf_list.append(physics.structure_factors(Z, N))
            target_list.append(
                row["BE_MeV"] if target == "be" else row["BEA_MeV"]
            )
            z_list.append(Z)
            n_list.append(N)
            a_list.append(Z + N)

        x       = torch.tensor(feat_list,   dtype=torch.float)
        s_ising = torch.tensor(sf_list,     dtype=torch.float)
        y       = torch.tensor(target_list, dtype=torch.float)

        # edges: neighbours in (Z, N) plane
        zn_to_idx = {
            (z, n): i for i, (z, n) in enumerate(zip(z_list, n_list))
        }
        src, dst, eattr = [], [], []
        for idx, (Z, N) in enumerate(zip(z_list, n_list)):
            for dz in range(-neighbor_dz, neighbor_dz + 1):
                for dn in range(-neighbor_dn, neighbor_dn + 1):
                    if dz == 0 and dn == 0:
                        continue
                    j = zn_to_idx.get((Z + dz, N + dn))
                    if j is not None:
                        src.append(idx)
                        dst.append(j)
                        eattr.append([float(dz), float(dn),
                                      float(abs(dz) + abs(dn))])

        edge_index = torch.tensor([src, dst], dtype=torch.long)
        edge_attr = (
            torch.tensor(eattr, dtype=torch.float)
            if eattr
            else torch.empty((0, 3), dtype=torch.float)
        )

        return Data(
            x=x,
            s_ising=s_ising,
            edge_index=edge_index,
            edge_attr=edge_attr,
            y=y,
            z_vals=torch.tensor(z_list, dtype=torch.long),
            n_vals=torch.tensor(n_list, dtype=torch.long),
            a_vals=torch.tensor(a_list, dtype=torch.long),
        )
