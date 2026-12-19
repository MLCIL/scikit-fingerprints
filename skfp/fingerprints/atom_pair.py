import warnings
from collections.abc import Collection, Sequence
from numbers import Integral

import numpy as np
from rdkit.Chem import Mol, MolToSmiles
from scipy.sparse import csr_array
from sklearn.utils._param_validation import Interval, InvalidParameterError

from skfp.bases import BaseFingerprintTransformer
from skfp.fingerprints._atom_invariants import (
    ATOM_INVARIANTS_PARAMETER_CONSTRAINTS,
    AtomInvariantsMixin,
)
from skfp.utils import ensure_mols, get_conf_id, require_mols_with_conformations


class AtomPairFingerprint(AtomInvariantsMixin, BaseFingerprintTransformer):
    """
    Atom Pair fingerprint.

    The implementation uses RDKit. This is a hashed fingerprint [1]_, where
    fragments are computed based on pairs of atoms and distance between them.

    Concretely, the hashed fragment is a triplet: (atom type 1, atom type 2, distance)

    Atom type takes into consideration:

    - atomic number
    - number of pi electrons
    - degree (number of bonds)

    Distance is normally the topological distance, i.e. length of the shortest path
    in the molecular graph (number of bonds between atoms). Only pairs with distance
    between ``min_distance`` and ``max_distance`` (both inclusive) are used.

    If ``use_3D`` is True, then the Euclidean distance between atoms in a conformation
    is used. Note that this uses ``conf_id`` property of input molecules, and requires
    them to have this property set.

    Values of count version are sensitive to the molecule size, since the number of
    shortest paths scales with square of heavy atom count (HAC). This can be offset
    by setting ``scale_by_hac`` to True (divide counts by HAC), or integer value greater
    than 1, which divides by HAC to the given power. Setting ``scale_by_hac=2`` makes
    values independent of molecule size.

    Parameters
    ----------
    fp_size : int, default=2048
        Size of output vectors, i.e. number of bits for each fingerprint. Must be
        positive.

    min_distance : int, default = 1
        Minimal distance between atoms. Must be positive and less or equal to
        ``max_distance``.

    max_distance : int, default = 30
        Maximal distance between atoms. Must be positive and greater or equal to
        ``min_distance``.

    use_pharmacophoric_invariants : bool, default=False
        Whether to use pharmacophoric invariants (atom types) instead of default ones.
        They are the same as in the FCFP fingerprint: Donor, Acceptor, Aromatic,
        Halogen, Basic, Acidic.

        If True, ``include_*`` invariant parameters are ignored.

        .. deprecated:: 2.2.0
            Use ``atom_invariants="pharmacophoric_invariants"`` instead.

    include_chirality : bool, default=False
        Whether to use chirality (CIP label) as an atom invariant component. Ignored if
        ``atom_invariants`` is set.

    use_3D : bool, default=False
        Whether to use 3D Euclidean distance matrix. If False, uses topological
        distances on molecular graph.

    count_simulation : bool, default=True
        Whether to use count simulation for approximating feature counts [3]_.

    count : bool, default=False
        Whether to return binary (bit) features, or their counts.

    scale_by_hac: bool or int, default=False
        Whether to scale count fingerprint by the heavy atom count (HAC) to
        obtain a proportionality to molecule size [2]_. If integer value is given,
        scaling uses given power of HAC, e.g. ``scale_by_hac=2`` divides counts by
        squared HAC. Using squared HAC results in values range [0, 1].

    atom_invariants : str or collection of str, default=None
        Atom invariants (atom types) to use. If set, it takes precedence over all
        ``include_*`` invariant parameters, which are then ignored. Can be a name of
        a preset: ``"ecfp_invariants"``, ``"atom_pair_invariants"``,
        ``"topological_torsion_invariants"``, ``"rdkit_invariants"`` or
        ``"pharmacophoric_invariants"``. Alternatively, can be a list, tuple or set of
        component names, e.g. ``["atomic_number", "donor"]``, in any order. ``None``
        means that components are selected by ``include_*`` parameters. See Notes for
        all names.

    include_neighbor_count, include_pi_electrons, include_atom_type : bool, default=True
        Whether to use given atom pair invariant components: number of heavy atom
        neighbors, number of pi electrons, element type. Ignored if ``atom_invariants``
        is set.

    include_donor, include_acceptor, include_aromatic : bool, default=False
        Whether to use given pharmacophoric invariant components: hydrogen bond donor,
        hydrogen bond acceptor, aromatic atom. Ignored if ``atom_invariants`` is set.

    include_halogen, include_basic, include_acidic : bool, default=False
        Whether to use given pharmacophoric invariant components: halogen, basic atom,
        acidic atom. Ignored if ``atom_invariants`` is set.

    include_atomic_number, include_total_degree, include_total_hydrogens : bool, default=False
        Whether to use given ECFP invariant components: atomic number, total degree,
        total number of hydrogens. Ignored if ``atom_invariants`` is set.

    include_formal_charge, include_mass_difference, include_ring_membership : bool, default=False
        Whether to use given ECFP invariant components: formal charge, difference
        between atomic mass and standard atomic weight, ring membership. Ignored if
        ``atom_invariants`` is set.

    include_topological_torsion_correction : bool, default=False
        Whether to subtract 2 from atom pair invariant codes, as RDKit topological
        torsion fingerprint does. Not an atom invariant component, but an additional
        option for compatibility with RDKit. It has an effect only if any atom pair
        component is used. Ignored if ``atom_invariants`` is set.

    explicit_default_invariants : bool, default=False
        Whether to always compute atom invariants in Python, even if selected
        components are the default invariants of an RDKit generator, e.g. ECFP or
        pharmacophoric ones. By default, RDKit generators are used in that case,
        since they are faster. Results are the same either way. Has no effect for
        ``"rdkit_invariants"`` preset, which is computed only by RDKit.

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
    n_features_out : int
        Number of output features, size of fingerprints. Equal to ``fp_size``.

    requires_conformers : bool
        Whether the fingerprint is 3D-based and requires molecules with conformers as
        inputs. This depends on the ``use_3D`` parameter, and has the same value. If the
        ``conf_id`` property is set, it will be used to determine the conformation.
        You can use :class:`~skfp.preprocessing.ConformerGenerator` to generate them.

    See Also
    --------
    :class:`TopologicalTorsionFingerprint` : Related fingerprint, but uses 4-atom paths.

    :class:`SECFPFingerprint` : Related fingerprint, which additionally uses circular
        substructures around each atom like ECFP fingerprint.

    Notes
    -----
    Atom invariants are selected either by ``atom_invariants``, or, if it is
    ``None``, by ``include_*`` parameters. Their defaults select default atom pair
    invariants. ``atom_invariants`` takes precedence, and if it is set,
    ``include_*`` invariant parameters are ignored. For example,
    ``include_donor=True`` uses default atom pair invariants together with hydrogen
    bond donor feature.

    Components, grouped by the RDKit invariants they come from, are:

    - atom pair: ``neighbor_count``, ``pi_electrons``, ``atom_type``, ``chirality``
      (CIP label)
    - pharmacophoric: ``donor``, ``acceptor``, ``aromatic``, ``halogen``, ``basic``,
      ``acidic``
    - ECFP: ``atomic_number``, ``total_degree``, ``total_hydrogens``,
      ``formal_charge``, ``mass_difference``, ``ring_membership``

    ``include_topological_torsion_correction`` is not an atom invariant component,
    but an additional option for compatibility with RDKit. RDKit topological torsion
    fingerprint subtracts 2 from atom pair invariant codes, and this option reproduces
    it. It is used by ``"topological_torsion_invariants"`` preset. It has an effect
    only with atom pair components. Combined with both atom pair and pharmacophoric
    components without ECFP components, resulting invariant values would not fit in
    32 bits, so it is ignored and a warning is raised.

    ``"rdkit_invariants"`` preset uses RDKit fingerprint atom invariants, based on
    atomic number and aromaticity. RDKit does not allow combining them with other
    invariants, so it is not built from components and ``include_*`` parameters are
    ignored. In particular, ``atomic_number`` and ``aromatic`` components together
    give different invariants.

    If selected components are exactly the ones computed by an RDKit invariant
    generator, it is used directly. Otherwise, invariants are computed in Python,
    which is slower. Results are the same in both cases.

    RDKit atom pair and topological torsion generators keep custom atom invariants
    only modulo 511 (2047 for atom pairs with chirality). Hence, invariants from
    different components may partially coincide in this fingerprint, even if they are
    different as integers.

    References
    ----------
    .. [1] `Raymond E. Carhart, Dennis H. Smith, and R. Venkataraghavan
        "Atom pairs as molecular features in structure-activity studies: definition
        and applications"
        J. Chem. Inf. Comput. Sci. 1985, 25, 2, 64-73
        <https://pubs.acs.org/doi/10.1021/ci00046a002>`_

    .. [2] `Mahendra Awale and Jean-Louis Reymond
        "Atom Pair 2D-Fingerprints Perceive 3D-Molecular Shape and Pharmacophores for
        Very Fast Virtual Screening of ZINC and GDB-17"
        J. Chem. Inf. Model. 2014, 54, 7, 1892-1907
        <https://pubs.acs.org/doi/10.1021/ci500232g>`_

    .. [3] `Gregory Landrum
        "Simulating count fingerprints"
        <https://greglandrum.github.io/rdkit-blog/posts/2021-07-06-simulating-counts.html>`_

    Examples
    --------
    >>> from skfp.fingerprints import AtomPairFingerprint
    >>> smiles = ["O", "CC", "[C-]#N", "CC=O"]
    >>> fp = AtomPairFingerprint()
    >>> fp
    AtomPairFingerprint()

    >>> fp.transform(smiles)
    array([[0, 0, 0, ..., 0, 0, 0],
           [0, 0, 0, ..., 0, 0, 0],
           [0, 0, 0, ..., 0, 0, 0],
           [0, 0, 0, ..., 0, 0, 0]], shape=(4, 2048), dtype=uint8)
    """

    _parameter_constraints: dict = {
        **BaseFingerprintTransformer._parameter_constraints,
        **ATOM_INVARIANTS_PARAMETER_CONSTRAINTS,
        "fp_size": [Interval(Integral, 1, None, closed="left")],  # pyright: ignore[reportAbstractUsage]
        "min_distance": [Interval(Integral, 1, None, closed="left")],  # pyright: ignore[reportAbstractUsage]
        "max_distance": [Interval(Integral, 1, None, closed="left")],  # pyright: ignore[reportAbstractUsage]
        "use_pharmacophoric_invariants": ["boolean"],
        "use_3D": ["boolean"],
        "count_simulation": ["boolean"],
        "scale_by_hac": ["boolean", Interval(Integral, 0, None, closed="left")],  # pyright: ignore[reportAbstractUsage]
    }

    def __init__(
        self,
        fp_size: int = 2048,
        min_distance: int = 1,
        max_distance: int = 30,
        use_pharmacophoric_invariants: bool = False,
        include_chirality: bool = False,
        use_3D: bool = False,
        count_simulation: bool = True,
        scale_by_hac: bool | int = False,
        count: bool = False,
        atom_invariants: str | Collection[str] | None = None,
        include_neighbor_count: bool = True,
        include_pi_electrons: bool = True,
        include_atom_type: bool = True,
        include_donor: bool = False,
        include_acceptor: bool = False,
        include_aromatic: bool = False,
        include_halogen: bool = False,
        include_basic: bool = False,
        include_acidic: bool = False,
        include_atomic_number: bool = False,
        include_total_degree: bool = False,
        include_total_hydrogens: bool = False,
        include_formal_charge: bool = False,
        include_mass_difference: bool = False,
        include_ring_membership: bool = False,
        include_topological_torsion_correction: bool = False,
        explicit_default_invariants: bool = False,
        sparse: bool = False,
        n_jobs: int | None = None,
        batch_size: int | None = None,
        verbose: int | dict = 0,
    ):
        super().__init__(
            n_features_out=fp_size,
            requires_conformers=use_3D,
            count=count,
            sparse=sparse,
            n_jobs=n_jobs,
            batch_size=batch_size,
            verbose=verbose,
        )
        self.fp_size = fp_size
        self.min_distance = min_distance
        self.max_distance = max_distance
        self.use_pharmacophoric_invariants = use_pharmacophoric_invariants
        self.include_chirality = include_chirality
        self.use_3D = use_3D
        self.count_simulation = count_simulation
        self.scale_by_hac = scale_by_hac
        self.atom_invariants = atom_invariants
        self.include_neighbor_count = include_neighbor_count
        self.include_pi_electrons = include_pi_electrons
        self.include_atom_type = include_atom_type
        self.include_donor = include_donor
        self.include_acceptor = include_acceptor
        self.include_aromatic = include_aromatic
        self.include_halogen = include_halogen
        self.include_basic = include_basic
        self.include_acidic = include_acidic
        self.include_atomic_number = include_atomic_number
        self.include_total_degree = include_total_degree
        self.include_total_hydrogens = include_total_hydrogens
        self.include_formal_charge = include_formal_charge
        self.include_mass_difference = include_mass_difference
        self.include_ring_membership = include_ring_membership
        self.include_topological_torsion_correction = (
            include_topological_torsion_correction
        )
        self.explicit_default_invariants = explicit_default_invariants

    def _validate_params(self) -> None:
        super()._validate_params()
        if self.max_distance < self.min_distance:
            raise InvalidParameterError(
                f"The max_distance parameter of {self.__class__.__name__} must be "
                f"greater or equal to min_distance, got: "
                f"min_distance={self.min_distance}, max_distance={self.max_distance}"
            )

    def transform(
        self, X: Sequence[str | Mol], copy: bool = False
    ) -> np.ndarray | csr_array:
        """
        Compute Atom Pair fingerprints.

        Parameters
        ----------
        X : {sequence, array-like} of shape (n_samples,)
            Sequence containing SMILES strings or RDKit ``Mol`` objects. If ``use_3D``
            is True, only ``Mol`` objects with computed conformations and with
            ``conf_id`` property are allowed.

        copy : bool, default=False
            Copy the input X or not.

        Returns
        -------
        X : {ndarray, sparse matrix} of shape (n_samples, self.fp_size)
            Array with fingerprints.
        """
        return super().transform(X, copy)

    def _calculate_fingerprint(self, X: Sequence[str | Mol]) -> np.ndarray | csr_array:
        from rdkit.Chem.rdFingerprintGenerator import GetAtomPairGenerator

        if self.use_3D:
            X = require_mols_with_conformations(X)
            conf_ids = [get_conf_id(mol) for mol in X]
        else:
            X = ensure_mols(X)
            conf_ids = [-1 for _ in X]

        # RDKit objects are created here, in the worker, since they can't be pickled
        invariants = self._get_atom_invariants()

        # RDKit includeChirality selects chiral built-in invariants, and for custom
        # invariants it changes the modulus applied to them (511 or 2047), so it must
        # match whether chirality is a selected component
        include_chirality = invariants.uses_chirality

        gen = GetAtomPairGenerator(
            fpSize=self.fp_size,
            minDistance=self.min_distance,
            maxDistance=self.max_distance,
            atomInvariantsGenerator=invariants.generator,
            includeChirality=include_chirality,
            countSimulation=self.count_simulation,
            use2D=not self.use_3D,
        )
        fp_func = (
            gen.GetCountFingerprintAsNumPy if self.count else gen.GetFingerprintAsNumPy
        )
        fps = [
            fp_func(mol, confId=conf_id, **invariants.fingerprint_kwargs(mol))
            for mol, conf_id in zip(X, conf_ids, strict=True)
        ]

        if self.scale_by_hac:
            if self.count:
                fps = [
                    self._scale_by_hac(fp, mol) for fp, mol in zip(fps, X, strict=False)
                ]
            else:
                warnings.warn(
                    "Scaling by HAC can only be applied to count vectors. "
                    "No HAC scaling will be applied."
                )

        return csr_array(fps) if self.sparse else np.array(fps)

    def _scale_by_hac(self, fingerprint: np.ndarray, mol: Mol) -> np.ndarray:
        hac = mol.GetNumHeavyAtoms()
        scale_factor = hac**self.scale_by_hac
        if scale_factor == 0:
            raise ZeroDivisionError(
                f"Got zero HAC scaling factor for SMILES '{MolToSmiles(mol)}' with "
                f"{hac} heavy atoms and scaling exponent {int(self.scale_by_hac)}"
            )

        return (100 * fingerprint) / scale_factor
