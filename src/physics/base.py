"""
Abstract base class for nuclear physics models.

Each physics model defines:
  1. How to compute Ising structure factors from (Z, N)
  2. How to compute binding energy from predicted parameters and structure factors
  3. Metadata: number of Ising factors, human-readable labels
"""

from abc import ABC, abstractmethod
from typing import List, Optional
import torch


class PhysicsModel(ABC):
    """Interface that every physics model must implement."""

    @property
    @abstractmethod
    def num_ising_factors(self) -> int:
        """Number of Ising structure-factor components."""

    @property
    @abstractmethod
    def factor_labels(self) -> List[str]:
        """Human-readable labels for each Ising factor (for logging)."""

    @abstractmethod
    def structure_factors(self, Z: int, N: int) -> List[float]:
        """
        Compute Ising structure factors for a single nucleus.
        Returns a list of length ``num_ising_factors``.
        """

    @abstractmethod
    def binding_energy(
        self,
        c: torch.Tensor,
        s: torch.Tensor,
        a_vals: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute predicted BE from GNN-predicted Ising parameters *c*
        and pre-computed structure factors *s*.

        Parameters
        ----------
        c : (N, K)  predicted Ising parameters
        s : (N, K)  structure factors
        a_vals : (N,)  mass numbers (may be needed for per-nucleon models)

        Returns
        -------
        be_pred : (N,)  predicted total binding energy in MeV
        """
