from collections import defaultdict
from collections.abc import Collection, Sequence
from itertools import combinations

import numpy as np
from rdkit.Chem import GetSymmSSSR, Mol, MolFromSmarts
from scipy.sparse import csr_array

from skfp.bases import BaseFingerprintTransformer
from skfp.fingerprints.pubchem.features import (
    COMPLEX_SMARTS_PATTERNS,
    DETAILED_ATOM_NEIGHBORHOODS,
    ELEMENTS_BINARY_VARIANT,
    ELEMENTS_COUNT_VARIANT,
    RING_FEATURES_BINARY_VARIANT,
    RING_FEATURES_COUNT_VARIANT,
    SIMPLE_ATOM_NEIGHBORHOODS,
    SIMPLE_ATOM_PAIRS,
    SIMPLE_SMARTS_PATTERNS,
)
from skfp.utils import ensure_mols

# sections 3-7, shared by binary and count variants
SMARTS_PATTERNS = (
    SIMPLE_ATOM_PAIRS
    + SIMPLE_ATOM_NEIGHBORHOODS
    + DETAILED_ATOM_NEIGHBORHOODS
    + SIMPLE_SMARTS_PATTERNS
    + COMPLEX_SMARTS_PATTERNS
)


class PubChemFingerprint(BaseFingerprintTransformer):
    """
    PubChem fingerprint, also known as CACTVS fingerprint.

    This is a custom implementation of descriptor-based PubChem substructure
    fingerprint, based on official PubChem definitions [1]_ and Chemistry Development
    Kit (CDK) implementation [2]_, including fixes proposed by Andrew Dalke [3]_.
    In particular, it works correctly with implicit hydrogens.

    Results can be slightly different from PubChem API due to usage of RDKit aromaticity
    model and approximation of the PubChem ring set (ESSSR). It is computed as symmetrized
    SSSR, plus outer perimeters of pairs of fused or bridged rings, e.g. naphthalene has
    two 6-membered rings and one 10-membered ring.

    Count version of this fingerprint uses counts instead of inequalities (e.g. count
    of carbons instead of C>=2, C>=4, ..., C>=32), and counts occurrences of SMARTS
    patterns (substructures) instead of only checking for their existence.

    Parameters
    ----------
    count : bool, default=False
        Whether to return binary (bit) features, or the count-based variant.

    sparse : bool, default=False
        Whether to return dense NumPy array, or sparse SciPy CSR array.

    n_jobs : int, default=None
        The number of jobs to run in parallel. :meth:`transform` is parallelized
        over the input molecules. ``None`` means 1 unless in a
        :obj:`joblib.parallel_backend` context. ``-1`` means using all processors.
        See scikit-learn documentation on ``n_jobs`` for more details.

    batch_size : int, default=None
        Number of inputs processed in each batch. ``None`` divides input data into
        equal-sized parts, as many as ``n_jobs``.

    verbose : int or dict, default=0
        Controls the verbosity when computing fingerprints.
        If a dictionary is passed, it is treated as kwargs for ``tqdm()``,
        and can be used to control the progress bar.

    Attributes
    ----------
    n_features_out : int = 881 or 757.
        Number of output features, size of fingerprints. Equal to 881 for the bit
        variant, and 757 for count.

    requires_conformers : bool = False
        This fingerprint uses only 2D molecular graphs and does not require conformers.

    References
    ----------
    .. [1] `PubChem Substructure Fingerprint
        <https://ftp.ncbi.nlm.nih.gov/pubchem/specifications/pubchem_fingerprints.txt>`_

    .. [2] `Chemistry Development Kit (CDK) PubchemFingerprinter
        <https://cdk.github.io/cdk/latest/docs/api/org/openscience/cdk/fingerprint/PubchemFingerprinter.html>`_

    .. [3] `Andrew Dalke
        "Implementing the CACTVS/PubChem substructure keys"
        <http://www.dalkescientific.com/writings/diary/archive/2011/01/20/implementing_cactvs_keys.html>`_

    Examples
    --------
    >>> from skfp.fingerprints import PubChemFingerprint
    >>> smiles = ["O", "CC", "[C-]#N", "CC=O"]
    >>> fp = PubChemFingerprint()
    >>> fp
    PubChemFingerprint()

    >>> fp.transform(smiles)
    array([[0, 0, 0, ..., 0, 0, 0],
           [1, 0, 0, ..., 0, 0, 0],
           [0, 0, 0, ..., 0, 0, 0],
           [1, 0, 0, ..., 0, 0, 0]], shape=(4, 881), dtype=uint8)
    """

    def __init__(
        self,
        count: bool = False,
        sparse: bool = False,
        n_jobs: int | None = None,
        batch_size: int | None = None,
        verbose: int | dict = 0,
    ):
        super().__init__(
            count=count,
            sparse=sparse,
            n_jobs=n_jobs,
            batch_size=batch_size,
            verbose=verbose,
        )
        self._smarts_patterns = [MolFromSmarts(smarts) for smarts in SMARTS_PATTERNS]
        self._element_thresholds = self._parse_element_thresholds()

    @staticmethod
    def _parse_element_thresholds() -> list[tuple[str, int]]:
        # e.g. "C >= 16" -> ("C", 16)
        thresholds = []
        for feature_name in ELEMENTS_BINARY_VARIANT:
            element, threshold = feature_name.split(" >= ")
            thresholds.append((element, int(threshold)))
        return thresholds

    @property
    def n_features_out(self) -> int:
        """
        Number of output features: 881 for binary variant, 757 for count.
        """
        return 757 if self.count else 881

    def get_feature_names_out(self, input_features=None) -> np.ndarray:  # noqa: ARG002
        """
        Get fingerprint output feature names.

        They differ depending on ``count`` parameter:

        - ``False``: features are canonical PubChem fingerprint, checking inequalities
          based on counts of different substructures
        - ``True``: features are simply substructure definitions that are counted

        Parameters
        ----------
        input_features : array-like of str or None, default=None
            Unused, kept for scikit-learn compatibility.

        Returns
        -------
        feature_names_out : ndarray of str objects
            PubChem feature names.
        """
        if not self.count:
            feature_names = ELEMENTS_BINARY_VARIANT + RING_FEATURES_BINARY_VARIANT
        else:
            feature_names = ELEMENTS_COUNT_VARIANT + RING_FEATURES_COUNT_VARIANT

        return np.asarray(feature_names + SMARTS_PATTERNS, dtype=object)

    def transform(
        self, X: Sequence[str | Mol], copy: bool = False
    ) -> np.ndarray | csr_array:
        """
        Compute PubChem fingerprints. Output shape depends on ``count``
        parameter.

        Parameters
        ----------
        X : {sequence, array-like} of shape (n_samples,)
            Sequence containing SMILES strings or RDKit ``Mol`` objects.

        copy : bool, default=False
            Copy the input X or not.

        Returns
        -------
        X : {ndarray, sparse matrix} of shape (n_samples, self.n_features_out)
            Array with fingerprints.
        """
        return super().transform(X, copy)

    def _calculate_fingerprint(self, X: Sequence[str | Mol]) -> np.ndarray | csr_array:
        X = ensure_mols(X)

        X = [self._get_pubchem_fingerprint(mol) for mol in X]
        return csr_array(X) if self.sparse else np.vstack(X)

    def _get_pubchem_fingerprint(self, mol: Mol) -> np.ndarray | csr_array:
        atom_counts = self._get_atom_counts(mol)
        ring_counts = self._get_ESSSR_ring_counts(mol)
        smarts_counts = self._get_smarts_match_counts(mol)

        if not self.count:
            atom_features = [
                atom_counts[element] >= threshold
                for element, threshold in self._element_thresholds
            ]
            ring_features = self._get_ring_binary_features(ring_counts)
        else:
            atom_features = [
                atom_counts[atom_type]  # type: ignore
                for atom_type in ELEMENTS_COUNT_VARIANT
            ]
            ring_features = self._get_ring_count_features(ring_counts)

        X = np.array(atom_features + ring_features + smarts_counts)

        if self.count:
            return X.astype(np.uint32)
        else:
            return (X > 0).astype(np.uint8)

    def _get_atom_counts(self, mol: Mol) -> dict[str, int]:
        counts: dict[str, int] = defaultdict(int)
        for atom in mol.GetAtoms():
            # includes hydrogens that are atoms in the molecular graph
            counts[atom.GetSymbol()] += 1
            # implicit and bracket hydrogens, e.g. [nH], excluding graph atoms
            counts["H"] += atom.GetTotalNumHs()

        return counts

    def _get_ESSSR_ring_counts(self, mol: Mol) -> dict[str, int]:
        counts: dict[str, int] = defaultdict(int)

        for ring_bonds in self._get_ESSSR_rings(mol):
            ring = self._get_ring_stats(mol, ring_bonds)
            size = ring["size"]

            counts[f"ring_size_{size}"] += 1

            # saturated or aromatic rings
            counts[f"ring_saturated_carbon_only_{size}"] += (
                ring["saturated_or_aromatic"] & ring["carbon_only"]
            )
            counts[f"ring_saturated_has_nitrogen_{size}"] += (
                ring["saturated_or_aromatic"] & ring["has_nitrogen"]
            )
            counts[f"ring_saturated_has_heteroatom_{size}"] += (
                ring["saturated_or_aromatic"] & ring["has_heteroatom"]
            )

            # unsaturated and non-aromatic rings
            counts[f"ring_unsaturated_carbon_only_{size}"] += (
                ring["unsaturated_and_non_aromatic"] & ring["carbon_only"]
            )
            counts[f"ring_unsaturated_has_nitrogen_{size}"] += (
                ring["unsaturated_and_non_aromatic"] & ring["has_nitrogen"]
            )
            counts[f"ring_unsaturated_has_heteroatom_{size}"] += (
                ring["unsaturated_and_non_aromatic"] & ring["has_heteroatom"]
            )

            counts[f"ring_aromatic_{size}"] += ring["aromatic"]
            counts[f"ring_hetero_aromatic_{size}"] += ring["hetero_aromatic"]

        return counts

    def _get_ESSSR_rings(self, mol: Mol) -> set[frozenset[int]]:
        # PubChem uses Extended SSSR (ESSSR), which apart from the smallest rings also
        # contains outer perimeters of ring pairs, e.g. 10-membered one in naphthalene

        # rings are represented as sets of bond indices
        sssr_rings = []
        for ring in GetSymmSSSR(mol):
            atoms = list(ring)
            bonds = frozenset(
                mol.GetBondBetweenAtoms(atoms[i - 1], atoms[i]).GetIdx()
                for i in range(len(atoms))
            )
            sssr_rings.append((set(atoms), bonds))

        rings = {bonds for _, bonds in sssr_rings}

        for (atoms_1, bonds_1), (atoms_2, bonds_2) in combinations(sssr_rings, 2):
            num_shared_atoms = len(atoms_1 & atoms_2)
            num_shared_bonds = len(bonds_1 & bonds_2)

            # perimeter is a single ring only if the shared part is one continuous path,
            # which always has one more atom than bonds
            if num_shared_bonds > 0 and num_shared_atoms == num_shared_bonds + 1:
                rings.add(bonds_1 ^ bonds_2)

        return rings

    def _get_ring_stats(
        self, mol: Mol, ring_bonds: Collection[int]
    ) -> dict[str, int | bool]:
        from rdkit.Chem import BondType

        bonds = [mol.GetBondWithIdx(bond_idx) for bond_idx in ring_bonds]
        elements = {
            atom.GetSymbol()
            for bond in bonds
            for atom in (bond.GetBeginAtom(), bond.GetEndAtom())
        }

        single = [bond.GetBondType() == BondType.SINGLE for bond in bonds]
        aromatic = [bond.GetIsAromatic() for bond in bonds]
        carbon_only = elements == {"C"}

        return {
            "size": len(bonds),
            "aromatic": all(aromatic),
            "hetero_aromatic": all(aromatic) and not carbon_only,
            "saturated_or_aromatic": all(
                s or a for s, a in zip(single, aromatic, strict=True)
            ),
            # requires all bonds to be unsaturated, so it is almost never true, e.g. it is
            # false for cyclohexene; this follows PubChem, which in practice does not set
            # those bits, despite defining them in the specification
            "unsaturated_and_non_aromatic": not any(single) and not any(aromatic),
            "carbon_only": carbon_only,
            "has_nitrogen": "N" in elements,
            "has_heteroatom": not carbon_only,
        }

    def _get_ring_binary_features(self, ring_counts: dict[str, int]) -> list[int]:
        # for each ring size, we have different number of binary features, for multiple
        # count thresholds, e.g. for 7-atom rings we have 2 sets of features (>=1, >=2),
        # and for 5-atom rings we have 5 sets
        ring_size_count_thresholds = {
            3: [1, 2],
            4: [1, 2],
            5: [1, 2, 3, 4, 5],
            6: [1, 2, 3, 4, 5],
            7: [1, 2],
            8: [1, 2],
            9: [1],
            10: [1],
        }

        features = []

        num_aromatic_rings = 0
        num_hetero_aromatic_rings = 0

        for size in range(3, 11):
            num_aromatic_rings += ring_counts[f"ring_aromatic_{size}"]
            num_hetero_aromatic_rings += ring_counts[f"ring_hetero_aromatic_{size}"]

            for threshold in ring_size_count_thresholds[size]:
                ring_size_features = [
                    ring_counts[f"ring_size_{size}"] >= threshold,
                    ring_counts[f"ring_saturated_carbon_only_{size}"] >= threshold,
                    ring_counts[f"ring_saturated_has_nitrogen_{size}"] >= threshold,
                    ring_counts[f"ring_saturated_has_heteroatom_{size}"] >= threshold,
                    ring_counts[f"ring_unsaturated_carbon_only_{size}"] >= threshold,
                    ring_counts[f"ring_unsaturated_has_nitrogen_{size}"] >= threshold,
                    ring_counts[f"ring_unsaturated_has_heteroatom_{size}"] >= threshold,
                ]
                features.extend(ring_size_features)

        aromatic_ring_features = [
            num_aromatic_rings >= 1,
            num_hetero_aromatic_rings >= 1,
            num_aromatic_rings >= 2,
            num_hetero_aromatic_rings >= 2,
            num_aromatic_rings >= 3,
            num_hetero_aromatic_rings >= 3,
            num_aromatic_rings >= 4,
            num_hetero_aromatic_rings >= 4,
        ]
        features.extend(aromatic_ring_features)

        features = [int(feat) for feat in features]
        return features

    def _get_ring_count_features(self, ring_counts: dict[str, int]) -> list[int]:
        # for each ring size, we count all ring features
        features = []

        num_aromatic_rings = 0
        num_hetero_aromatic_rings = 0

        for size in range(3, 11):
            num_aromatic_rings += ring_counts[f"ring_aromatic_{size}"]
            num_hetero_aromatic_rings += ring_counts[f"ring_hetero_aromatic_{size}"]

            ring_size_features = [
                ring_counts[f"ring_size_{size}"],
                ring_counts[f"ring_saturated_carbon_only_{size}"],
                ring_counts[f"ring_saturated_has_nitrogen_{size}"],
                ring_counts[f"ring_saturated_has_heteroatom_{size}"],
                ring_counts[f"ring_unsaturated_carbon_only_{size}"],
                ring_counts[f"ring_unsaturated_has_nitrogen_{size}"],
                ring_counts[f"ring_unsaturated_has_heteroatom_{size}"],
            ]
            features.extend(ring_size_features)

        features.append(num_aromatic_rings)
        features.append(num_hetero_aromatic_rings)

        return features

    def _get_smarts_match_counts(self, mol: Mol) -> list[int]:
        if self.count:
            return [
                len(mol.GetSubstructMatches(pattern))
                for pattern in self._smarts_patterns
            ]

        # binary variant only checks existence, which stops at the first match
        return [mol.HasSubstructMatch(pattern) for pattern in self._smarts_patterns]
