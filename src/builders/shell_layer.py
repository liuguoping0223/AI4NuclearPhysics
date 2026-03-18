"""
Shell-layer graph builder (Scheme B).

Physical picture
----------------
Each nucleus (Z, N) is represented as a **per-orbital graph**: every
occupied shell-model orbital (identified by quantum numbers n, l, j)
is a node.  Proton orbitals and neutron orbitals form two subgraphs
connected by inter-species edges.

Node features are the orbital quantum numbers and occupation:
  (n, l, j, 2j+1, occupation, fill_fraction, isospin, shell_index,
   is_closed, is_valence, cumulative_filled)

Edges encode physical couplings:
  - intra-species: between orbitals of the same nucleon type
  - inter-species: between proton and neutron orbitals
  - same-shell:    orbitals in the same major shell (stronger coupling)

This builder works with ShellLayerIsing physics model.

Shell model filling order (with spin-orbit coupling)
----------------------------------------------------
The standard sequence reproducing magic numbers 2, 8, 20, 28, 50, 82, 126:

  1s1/2(2)  |  1p3/2(4) 1p1/2(2)  |  1d5/2(6) 2s1/2(2) 1d3/2(4)  |
  1f7/2(8)  |  2p3/2(4) 1f5/2(6) 2p1/2(2) 1g9/2(10)  |
  1g7/2(8) 2d5/2(6) 2d3/2(4) 3s1/2(2) 1h11/2(12)  |
  1h9/2(10) 2f7/2(8) 2f5/2(6) 3p3/2(4) 3p1/2(2) 1i13/2(14)  |
  ...
"""

import torch
import pandas as pd
from torch_geometric.data import Data, Batch

from ..physics.base import PhysicsModel
from .base import GraphBuilder


# ================================================================== #
# Shell model orbital table (spin-orbit coupling filling order)
# ================================================================== #
# Each entry: (n, l, j_times_2, major_shell)
# j_times_2 = 2*j to keep integer; degeneracy = j_times_2 + 1
# major_shell is the shell closure index (1-based)
#
# Spectroscopic notation: l -> s(0) p(1) d(2) f(3) g(4) h(5) i(6) j(7)
# ================================================================== #
SHELL_MODEL_ORBITALS = [
    # major shell 1  (magic 2)
    (1, 0, 1, 1),   # 1s1/2   deg=2   cum=2

    # major shell 2  (magic 8)
    (1, 1, 3, 2),   # 1p3/2   deg=4   cum=6
    (1, 1, 1, 2),   # 1p1/2   deg=2   cum=8

    # major shell 3  (magic 20)
    (1, 2, 5, 3),   # 1d5/2   deg=6   cum=14
    (2, 0, 1, 3),   # 2s1/2   deg=2   cum=16
    (1, 2, 3, 3),   # 1d3/2   deg=4   cum=20

    # major shell 4  (magic 28)
    (1, 3, 7, 4),   # 1f7/2   deg=8   cum=28

    # major shell 5  (magic 50)
    (2, 1, 3, 5),   # 2p3/2   deg=4   cum=32
    (1, 3, 5, 5),   # 1f5/2   deg=6   cum=38
    (2, 1, 1, 5),   # 2p1/2   deg=2   cum=40
    (1, 4, 9, 5),   # 1g9/2   deg=10  cum=50

    # major shell 6  (magic 82)
    (1, 4, 7, 6),   # 1g7/2   deg=8   cum=58
    (2, 2, 5, 6),   # 2d5/2   deg=6   cum=64
    (2, 2, 3, 6),   # 2d3/2   deg=4   cum=68
    (3, 0, 1, 6),   # 3s1/2   deg=2   cum=70
    (1, 5, 11, 6),  # 1h11/2  deg=12  cum=82

    # major shell 7  (magic 126)
    (1, 5, 9, 7),   # 1h9/2   deg=10  cum=92
    (2, 3, 7, 7),   # 2f7/2   deg=8   cum=100
    (2, 3, 5, 7),   # 2f5/2   deg=6   cum=106
    (3, 1, 3, 7),   # 3p3/2   deg=4   cum=110
    (3, 1, 1, 7),   # 3p1/2   deg=2   cum=112
    (1, 6, 13, 7),  # 1i13/2  deg=14  cum=126

    # beyond 126 (for superheavy nuclei, up to ~184)
    (2, 4, 9, 8),   # 2g9/2   deg=10  cum=136
    (1, 6, 11, 8),  # 1i11/2  deg=12  cum=148
    (3, 2, 5, 8),   # 3d5/2   deg=6   cum=154
    (2, 4, 7, 8),   # 2g7/2   deg=8   cum=162
    (4, 0, 1, 8),   # 4s1/2   deg=2   cum=164
    (3, 2, 3, 8),   # 3d3/2   deg=4   cum=168
    (1, 7, 15, 8),  # 1j15/2  deg=16  cum=184
]

# Pre-compute cumulative capacities
_CUMULATIVE = []
_cum = 0
for _, _, j2, _ in SHELL_MODEL_ORBITALS:
    _cum += j2 + 1
    _CUMULATIVE.append(_cum)

# Spectroscopic letters
_L_LABELS = "spdfghijk"


def orbital_label(n: int, l: int, j2: int) -> str:
    l_char = _L_LABELS[l] if l < len(_L_LABELS) else f"[{l}]"
    return f"{n}{l_char}{j2}/2"


# ================================================================== #
# Fill orbitals for a given nucleon count
# ================================================================== #
def fill_orbitals(num_nucleons: int) -> list[dict]:
    """
    Fill shell-model orbitals for ``num_nucleons`` protons or neutrons.

    Returns a list of dicts, one per *occupied* orbital:
        {n, l, j2, major_shell, capacity, occupation, fill_frac,
         is_closed, is_valence, orbital_idx, cumulative}
    """
    remaining = num_nucleons
    result = []
    for idx, (n, l, j2, shell) in enumerate(SHELL_MODEL_ORBITALS):
        if remaining <= 0:
            break
        cap = j2 + 1
        occ = min(remaining, cap)
        remaining -= occ
        result.append({
            "n": n,
            "l": l,
            "j2": j2,
            "major_shell": shell,
            "capacity": cap,
            "occupation": occ,
            "fill_frac": occ / cap,
            "is_closed": float(occ == cap),
            "is_valence": 0.0,  # will be set below
            "orbital_idx": idx,
            "cumulative": _CUMULATIVE[idx],
        })
    # mark the last orbital as valence (if partially filled)
    if result and result[-1]["occupation"] < result[-1]["capacity"]:
        result[-1]["is_valence"] = 1.0
    return result


# ================================================================== #
# Node feature vector for one orbital
# ================================================================== #
def orbital_node_features(orb: dict, isospin: float) -> list[float]:
    """
    Build the feature vector for a single orbital node.

    Features (13-dim):
      0: n                principal quantum number
      1: l                orbital angular momentum
      2: j (= j2/2)      total angular momentum
      3: 2j+1             degeneracy / capacity
      4: occupation       number of nucleons in this orbital
      5: fill_fraction    occupation / capacity
      6: isospin          +1 for proton, -1 for neutron
      7: major_shell      shell closure index (1-7+)
      8: is_closed        1 if fully occupied, 0 otherwise
      9: is_valence       1 if this is the valence (last partially filled) orbital
     10: orbital_idx      sequential index in filling order (0-based)
     11: cumulative       cumulative capacity up to and including this orbital
     12: l*(l+1)          centrifugal term (related to orbital energy)
    """
    return [
        float(orb["n"]),
        float(orb["l"]),
        float(orb["j2"]) / 2.0,
        float(orb["capacity"]),
        float(orb["occupation"]),
        orb["fill_frac"],
        isospin,
        float(orb["major_shell"]),
        orb["is_closed"],
        orb["is_valence"],
        float(orb["orbital_idx"]),
        float(orb["cumulative"]),
        float(orb["l"] * (orb["l"] + 1)),
    ]


NUM_ORBITAL_FEATURES = 13


# ================================================================== #
# Build edges between orbital nodes of a single nucleus
# ================================================================== #
def _build_intra_edges(
    orbitals: list[dict],
    offset: int,
) -> tuple[list, list, list]:
    """
    Fully connect orbitals of the same species.
    Returns (src, dst, edge_features) lists.
    Edge features: [delta_n, delta_l, delta_j, same_shell, delta_occ]
    """
    src, dst, attr = [], [], []
    n = len(orbitals)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            oi, oj = orbitals[i], orbitals[j]
            src.append(offset + i)
            dst.append(offset + j)
            attr.append([
                float(oj["n"] - oi["n"]),
                float(oj["l"] - oi["l"]),
                float(oj["j2"] - oi["j2"]) / 2.0,
                float(oi["major_shell"] == oj["major_shell"]),
                float(oj["occupation"] - oi["occupation"]),
            ])
    return src, dst, attr


def _build_inter_edges(
    orb_p: list[dict],
    orb_n: list[dict],
    offset_p: int,
    offset_n: int,
) -> tuple[list, list, list]:
    """
    Connect proton orbitals to neutron orbitals (bidirectional).
    Edge features: [delta_n, delta_l, delta_j, same_shell, delta_occ]
    """
    src, dst, attr = [], [], []
    for i, op in enumerate(orb_p):
        for j, on in enumerate(orb_n):
            # p -> n
            src.append(offset_p + i)
            dst.append(offset_n + j)
            attr.append([
                float(on["n"] - op["n"]),
                float(on["l"] - op["l"]),
                float(on["j2"] - op["j2"]) / 2.0,
                float(op["major_shell"] == on["major_shell"]),
                float(on["occupation"] - op["occupation"]),
            ])
            # n -> p
            src.append(offset_n + j)
            dst.append(offset_p + i)
            attr.append([
                float(op["n"] - on["n"]),
                float(op["l"] - on["l"]),
                float(op["j2"] - on["j2"]) / 2.0,
                float(on["major_shell"] == op["major_shell"]),
                float(op["occupation"] - on["occupation"]),
            ])
    return src, dst, attr


NUM_EDGE_FEATURES = 5


# ================================================================== #
# Shell-layer graph builder
# ================================================================== #
class ShellLayerBuilder(GraphBuilder):
    """
    Build one graph per nucleus where nodes are occupied orbitals.

    For a nucleus (Z, N), proton orbitals and neutron orbitals are filled
    according to the shell model.  Each occupied orbital becomes a node.
    Edges:
      - intra-species: full connectivity among proton orbitals,
        and among neutron orbitals
      - inter-species: full connectivity between proton and neutron orbitals
    """

    def build(
        self,
        df: pd.DataFrame,
        physics: PhysicsModel,
        target: str = "be",
        **kwargs,
    ) -> list[Data]:
        """Return a list of Data objects, one per nucleus."""
        graphs = []
        for _, row in df.iterrows():
            Z, N = int(row["Z"]), int(row["N"])
            A = Z + N
            y_val = row["BE_MeV"] if target == "be" else row["BEA_MeV"]

            # fill proton and neutron orbitals
            orb_p = fill_orbitals(Z)
            orb_n = fill_orbitals(N)

            n_p = len(orb_p)
            n_n = len(orb_n)
            n_nodes = n_p + n_n

            # ── node features ──
            feat = []
            for orb in orb_p:
                feat.append(orbital_node_features(orb, isospin=+1.0))
            for orb in orb_n:
                feat.append(orbital_node_features(orb, isospin=-1.0))

            x = torch.tensor(feat, dtype=torch.float)

            # ── structure factors per orbital ──
            sf_list = []
            for orb in orb_p:
                sf_list.append(physics.structure_factors(Z, N, orb, isospin=+1))
            for orb in orb_n:
                sf_list.append(physics.structure_factors(Z, N, orb, isospin=-1))
            s_ising = torch.tensor(sf_list, dtype=torch.float)

            # ── edges ──
            src_all, dst_all, attr_all = [], [], []

            # intra-proton
            s, d, a = _build_intra_edges(orb_p, offset=0)
            src_all.extend(s); dst_all.extend(d); attr_all.extend(a)

            # intra-neutron
            s, d, a = _build_intra_edges(orb_n, offset=n_p)
            src_all.extend(s); dst_all.extend(d); attr_all.extend(a)

            # inter-species
            s, d, a = _build_inter_edges(orb_p, orb_n, offset_p=0, offset_n=n_p)
            src_all.extend(s); dst_all.extend(d); attr_all.extend(a)

            edge_index = (
                torch.tensor([src_all, dst_all], dtype=torch.long)
                if src_all
                else torch.empty((2, 0), dtype=torch.long)
            )
            edge_attr = (
                torch.tensor(attr_all, dtype=torch.float)
                if attr_all
                else torch.empty((0, NUM_EDGE_FEATURES), dtype=torch.float)
            )

            g = Data(
                x=x,
                s_ising=s_ising,
                edge_index=edge_index,
                edge_attr=edge_attr,
                y=torch.tensor([y_val], dtype=torch.float),
                z_val=torch.tensor([Z], dtype=torch.long),
                n_val=torch.tensor([N], dtype=torch.long),
                a_val=torch.tensor([A], dtype=torch.long),
                num_proton_orbitals=torch.tensor([n_p], dtype=torch.long),
                num_neutron_orbitals=torch.tensor([n_n], dtype=torch.long),
            )
            graphs.append(g)

        return graphs
