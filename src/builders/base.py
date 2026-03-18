"""
Abstract base class for graph builders.

Each builder takes a DataFrame of nuclei and a PhysicsModel, and returns
a PyG ``Data`` object (or list of Data objects) ready for training.
"""

from abc import ABC, abstractmethod
from typing import List, Union
import pandas as pd
from torch_geometric.data import Data

from ..physics.base import PhysicsModel


class GraphBuilder(ABC):
    """Interface that every graph builder must implement."""

    @abstractmethod
    def build(
        self,
        df: pd.DataFrame,
        physics: PhysicsModel,
        target: str = "be",
        **kwargs,
    ) -> Union[Data, List[Data]]:
        """
        Build graph(s) from nuclear data.

        Parameters
        ----------
        df : DataFrame with at least columns Z, N, A, BE_MeV, BEA_MeV
        physics : the physics model that supplies structure factors
        target : "be" (total) or "be_per_a"
        **kwargs : builder-specific options

        Returns
        -------
        PyG Data object (single global graph) or list of Data objects.
        """
