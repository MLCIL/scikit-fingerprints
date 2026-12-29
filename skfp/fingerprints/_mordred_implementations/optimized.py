from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike
from rdkit.Chem import Mol

from skfp.fingerprints._mordred_implementations.base import BaseMordredImplementation
from skfp.fingerprints._optimized_mordred import calculator


class OptimizedMordredImplementation(BaseMordredImplementation):
    """
    Optimized Mordred descriptors, built from scratch.
    """

    def __init__(
        self,
        use_3D: bool,
        timeout: float,
        max_ring_system_rank: int,
        max_num_cycles: int,
    ):
        self.use_3D = use_3D
        self.timeout = timeout
        self.max_ring_system_rank = max_ring_system_rank
        self.max_num_cycles = max_num_cycles

    def get_feature_names(self) -> np.ndarray:
        return calculator.get_feature_names(self.use_3D)

    def compute(self, mols: Sequence[Mol]) -> list[ArrayLike]:
        return [
            calculator.compute(
                mol=mol,
                use_3D=self.use_3D,
                timeout=self.timeout,
                max_ring_system_rank=self.max_ring_system_rank,
                max_num_cycles=self.max_num_cycles,
            )
            for mol in mols
        ]
