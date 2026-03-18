"""
Nuclear chart graph builder — mean-field Ising formulation.

Physical picture
----------------
Each nucleus (Z, N) is an Ising system of A nucleons.  Every nucleon carries
two quantum numbers:

* **spin**    σ_i = ±1   (intrinsic spin projection)
* **isospin** τ_i = ±1   (proton = +1, neutron = −1)

Under the mean-field approximation the Ising energy reduces to a linear
combination of 7 *structure factors* S_k(Z,N) that are fully determined by
(Z, N), weighted by 7 *Ising parameters* c_k that the GNN learns for each
nucleus.

    BE(Z,N) = Σ_k  c_k(Z,N) · S_k(Z,N)
"""

import torch
import pandas as pd
from torch_geometric.data import Data

MAGIC_NUMBERS = [2, 8, 20, 28, 50, 82, 126]


# ------------------------------------------------------------------ #
# helpers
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


# ------------------------------------------------------------------ #
# Ising structure factors
# ------------------------------------------------------------------ #
def ising_structure_factors(Z: int, N: int) -> list:
    """
    Compute 7 mean-field Ising structure factors, **per nucleon**.

    Dividing every factor by A keeps them O(1)–O(100) regardless of nuclear
    mass, so the GNN-predicted Ising parameters c_k live on the natural
    MeV-per-nucleon scale.

    The predicted energy is:
        BE/A = Σ_k c_k · s_k          (per-nucleon Ising energy)
        BE   = A · Σ_k c_k · s_k      (total, if needed)

    Returns [s1, …, s7]:
        s1 = Z(Z-1) / (2A)       pp pair density    (τ·τ coupling)
        s2 = N(N-1) / (2A)       nn pair density
        s3 = Z·N / A             pn pair density
        s4 = Z / A               proton  fraction   (isospin field)
        s5 = N / A               neutron fraction
        s6 = (Z//2) / A          proton  spin-pair density
        s7 = (N//2) / A          neutron spin-pair density
    """
    Zf, Nf = float(Z), float(N)
    Af = Zf + Nf
    return [
        Zf * (Zf - 1.0) / (2.0 * Af),   # s1: pp pair density
        Nf * (Nf - 1.0) / (2.0 * Af),   # s2: nn pair density
        Zf * Nf / Af,                    # s3: pn pair density
        Zf / Af,                         # s4: proton fraction
        Nf / Af,                         # s5: neutron fraction
        float(Z // 2) / Af,             # s6: proton spin-pair density
        float(N // 2) / Af,             # s7: neutron spin-pair density
    ]

NUM_ISING_FACTORS = 7


# ------------------------------------------------------------------ #
# node features (for GNN input, to learn per-nucleus Ising parameters)
# ------------------------------------------------------------------ #
def nuclear_features(Z: int, N: int) -> list:
    """
    Physics-informed features that help the GNN predict nucleus-dependent
    Ising parameters.  These are NOT the Ising structure factors themselves
    — they encode the environment that *causes* J and h to vary across nuclei.
    """
    A  = Z + N
    Af = float(A)
    Zf = float(Z)
    Nf = float(N)

    z_frac      = Zf / Af
    n_frac      = Nf / Af
    asymmetry   = (Nf - Zf) / Af                       # (N-Z)/A
    a_third     = Af ** (1.0 / 3.0)                     # ~ nuclear radius

    z_magic_d   = float(_nearest_magic_distance(Z))
    n_magic_d   = float(_nearest_magic_distance(N))
    z_valence   = float(_valence_nucleons(Z))
    n_valence   = float(_valence_nucleons(N))
    z_is_magic  = _is_magic(Z)
    n_is_magic  = _is_magic(N)

    z_even      = float(Z % 2 == 0)
    n_even      = float(N % 2 == 0)

    return [
        Zf, Nf, Af,                                    # 0-2   basic
        z_frac, n_frac, asymmetry, a_third,             # 3-6   composition
        z_magic_d, n_magic_d,                           # 7-8   shell distance
        z_valence, n_valence,                           # 9-10  valence nucleons
        z_is_magic, n_is_magic,                         # 11-12 magic flags
        z_even, n_even,                                 # 13-14 parity
    ]

NUM_NODE_FEATURES = 15


# ------------------------------------------------------------------ #
# graph construction
# ------------------------------------------------------------------ #
def build_nuclear_chart_graph(
    df: pd.DataFrame,
    target: str = "be",
    neighbor_dz: int = 2,
    neighbor_dn: int = 2,
) -> Data:
    """
    Build the nuclear chart graph for the mean-field Ising model.

    Each node carries:
        x        – nuclear features (for GNN input)        (N, 15)
        s_ising  – Ising structure factors                  (N, 7)
        y        – target binding energy                    (N,)
    """
    feat_list, sf_list, target_list = [], [], []
    z_list, n_list, a_list = [], [], []

    for _, row in df.iterrows():
        Z, N = int(row["Z"]), int(row["N"])
        feat_list.append(nuclear_features(Z, N))
        sf_list.append(ising_structure_factors(Z, N))
        target_list.append(row["BE_MeV"] if target == "be" else row["BEA_MeV"])
        z_list.append(Z)
        n_list.append(N)
        a_list.append(Z + N)

    x       = torch.tensor(feat_list,   dtype=torch.float)
    s_ising = torch.tensor(sf_list,     dtype=torch.float)
    y       = torch.tensor(target_list, dtype=torch.float)

    # ── Edges: neighbours in (Z, N) plane ──
    zn_to_idx = {(z, n): i for i, (z, n) in enumerate(zip(z_list, n_list))}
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
    edge_attr  = (torch.tensor(eattr, dtype=torch.float)
                  if eattr else torch.empty((0, 3), dtype=torch.float))

    graph = Data(
        x=x,
        s_ising=s_ising,
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=y,
        z_vals=torch.tensor(z_list, dtype=torch.long),
        n_vals=torch.tensor(n_list, dtype=torch.long),
        a_vals=torch.tensor(a_list, dtype=torch.long),
    )
    return graph
