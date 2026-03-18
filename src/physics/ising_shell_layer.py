"""
Shell-layer Ising physics model.

Physical picture
----------------
Instead of 7 global mean-field factors, this model assigns per-orbital
Ising structure factors.  Each occupied orbital (n, l, j) with occupation
``occ`` nucleons contributes to the total binding energy through local
structure factors that the GNN learns to weight.

The Ising Hamiltonian at the orbital level:

    BE = sum_i  c_i^T . s_i

where i runs over all occupied orbitals (both proton and neutron),
c_i are GNN-predicted per-orbital Ising parameters, and s_i are
analytically computed per-orbital structure factors.

Per-orbital structure factors (8-dim)
-------------------------------------
For an orbital with quantum numbers (n, l, j), occupation ``occ``,
capacity ``cap = 2j+1``, and isospin tau (+1 proton, -1 neutron):

  s0 = occ * (occ - 1) / 2       intra-orbital pair count (same-species pairs)
  s1 = occ                        single-particle contribution
  s2 = occ / A                    fractional weight in nucleus
  s3 = (occ // 2)                 spin-paired count within orbital
  s4 = occ * (cap - occ) / cap    "openness" — how far from closed shell
  s5 = occ * tau                  isospin-weighted occupation
  s6 = occ * l * (l+1) / A       centrifugal (orbital energy proxy)
  s7 = occ * j*(j+1) / A         total angular momentum contribution

The GNN predicts 8 Ising parameters per node (orbital), and the
total BE is the sum over all orbital contributions.
"""

from typing import List, Optional
import torch
from .base import PhysicsModel


class ShellLayerIsing(PhysicsModel):
    """Per-orbital Ising model with 8 structure factors per orbital."""

    @property
    def num_ising_factors(self) -> int:
        return 8

    @property
    def factor_labels(self) -> List[str]:
        return [
            "J_intra  (intra-orbital pairing)",
            "h_sp     (single-particle energy)",
            "w_frac   (fractional weight)",
            "Delta    (spin pairing)",
            "open     (shell openness)",
            "h_tau    (isospin-weighted)",
            "V_cent   (centrifugal)",
            "V_so     (spin-orbit j(j+1))",
        ]

    def structure_factors(
        self, Z: int, N: int, orb: dict, isospin: int = +1
    ) -> List[float]:
        """
        Compute per-orbital structure factors.

        Parameters
        ----------
        Z, N : proton and neutron numbers of the nucleus
        orb : dict with keys {n, l, j2, occupation, capacity, ...}
        isospin : +1 for proton orbital, -1 for neutron orbital
        """
        occ = float(orb["occupation"])
        cap = float(orb["capacity"])
        A = float(Z + N)
        l = float(orb["l"])
        j = float(orb["j2"]) / 2.0
        tau = float(isospin)

        return [
            occ * (occ - 1.0) / 2.0,              # s0: intra-orbital pairs
            occ,                                    # s1: single-particle
            occ / A,                                # s2: fractional weight
            float(int(orb["occupation"]) // 2),     # s3: spin-paired count
            occ * (cap - occ) / cap if cap > 0 else 0.0,  # s4: openness
            occ * tau,                              # s5: isospin-weighted
            occ * l * (l + 1.0) / A,               # s6: centrifugal
            occ * j * (j + 1.0) / A,               # s7: spin-orbit
        ]

    def binding_energy(
        self,
        c: torch.Tensor,
        s: torch.Tensor,
        a_vals: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        BE = sum over orbitals of (c_i . s_i).

        For batched graphs (PyG Batch), the caller should use
        scatter_add on batch indices to sum per-orbital contributions
        to per-nucleus BE.  Here we just return the per-node dot product
        (the caller handles aggregation).
        """
        return (c * s).sum(dim=1)
