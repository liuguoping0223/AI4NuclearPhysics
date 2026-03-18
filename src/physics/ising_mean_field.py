"""
Mean-field Ising physics model (7 structure factors).

Physical picture: each nucleus (Z,N) is an Ising system of A nucleons,
each carrying spin sigma=+/-1 and isospin tau=+/-1.  Under mean-field
approximation the energy reduces to 7 per-nucleon structure factors
weighted by 7 learned Ising parameters:

    BE/A = sum_k  c_k * s_k
    BE   = A * sum_k  c_k * s_k
"""

from typing import List, Optional
import torch
from .base import PhysicsModel


class MeanFieldIsing(PhysicsModel):
    """7-factor mean-field Ising model."""

    @property
    def num_ising_factors(self) -> int:
        return 7

    @property
    def factor_labels(self) -> List[str]:
        return [
            "J_pp  (pp coupling)",
            "J_nn  (nn coupling)",
            "J_pn  (pn coupling)",
            "h_p   (proton field)",
            "h_n   (neutron field)",
            "D_p   (proton spin-pair)",
            "D_n   (neutron spin-pair)",
        ]

    def structure_factors(self, Z: int, N: int) -> list[float]:
        """
        7 per-nucleon structure factors for the mean-field Ising model.

        s1 = Z(Z-1)/(2A)   pp pair density
        s2 = N(N-1)/(2A)   nn pair density
        s3 = Z*N/A          pn pair density
        s4 = Z/A            proton fraction
        s5 = N/A            neutron fraction
        s6 = (Z//2)/A       proton spin-pair density
        s7 = (N//2)/A       neutron spin-pair density
        """
        Zf, Nf = float(Z), float(N)
        Af = Zf + Nf
        return [
            Zf * (Zf - 1.0) / (2.0 * Af),
            Nf * (Nf - 1.0) / (2.0 * Af),
            Zf * Nf / Af,
            Zf / Af,
            Nf / Af,
            float(Z // 2) / Af,
            float(N // 2) / Af,
        ]

    def binding_energy(
        self,
        c: torch.Tensor,
        s: torch.Tensor,
        a_vals: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """BE = A * sum_k c_k * s_k  (per-nucleon model scaled to total)."""
        bea_pred = (c * s).sum(dim=1)  # per-nucleon energy
        if a_vals is not None:
            return bea_pred * a_vals.float()
        return bea_pred
