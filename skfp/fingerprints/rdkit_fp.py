from collections.abc import Collection, Sequence
from numbers import Integral

import numpy as np
from rdkit.Chem import Mol
from scipy.sparse import csr_array
from sklearn.utils._param_validation import Interval, InvalidParameterError

from skfp.bases import BaseFingerprintTransformer
from skfp.fingerprints._atom_invariants import (
    ATOM_INVARIANTS_PARAMETER_CONSTRAINTS,
    RDKIT_INVARIANTS_PRESET,
    AtomInvariantsMixin,
)
from skfp.utils import ensure_mols


class RDKitFingerprint(AtomInvariantsMixin, BaseFingerprintTransformer):
    """
    RDKit fingerprint.

    This fingerprint is an RDKit original [1]_. This is a hashed fingerprint,
    where fragments are created from small subgraphs on the molecular graph.

    For a given molecule, all paths between ``min_path`` and ``max_path`` (inclusive)
    are extracted and hashed, based on bond invariants (see below). Those are any
    subgraphs, unless ``linear_paths_only`` is set to True. Note that all explicit
    atoms, including hydrogens if present, are used.

    Each subgraph is hashed. Based on this hash value, ``nBitsPerHash`` pseudorandom
    numbers are generated and used to set bits in the resulting fingerprint. Finally,
    it is folded to ``fp_size`` length.

    Subgraphs are identified based on bonds constituting them. Bonds invariants (types,
    features) take into consideration:

    - atomic numbers and aromaticity of bonded atoms
    - degrees of bonded atoms
    - bond type/order (single, double, triple, aromatic)

    For more details on fingerprints of this type, see Daylight documentation [2]_.

    Parameters
    ----------
    fp_size : int, default=2048
        Size of output vectors, i.e. number of bits for each fingerprint. Must be
        positive.

    min_path : int, default=1
        Minimal length of paths used, in bonds. Default value means that at least
        2-atom subgraphs are used.

    max_path : int, default=7
        Maximal length of paths used, in bonds.

    use_pharmacophoric_invariants : bool, default=False
        Whether to use pharmacophoric invariants (atom types) instead of default ones.
        They are the same as in the FCFP fingerprint: Donor, Acceptor, Aromatic,
        Halogen, Basic, Acidic.

        If True, ``include_*`` invariant parameters and default ``atom_invariants``
        are ignored.

        .. deprecated:: 2.2.0
            Use ``atom_invariants="pharmacophoric_invariants"`` instead.

    use_bond_order : bool, default=True
        Whether to take bond order (type) into consideration when hashing subgraphs.
        False means that only graph topology (subgraph shape) is used.

    num_bits_per_feature : int, default=2
        How many bits to set for each subgraph.

    linear_paths_only : bool, default=False
        Whether to use only linear paths, instead of any subgraphs.

    count_simulation : bool, default=False
        Whether to use count simulation for approximating feature counts [3]_.

    count : bool, default=False
        Whether to return binary (bit) features, or their counts.

    atom_invariants : str or collection of str, default="rdkit_invariants"
        Atom invariants (atom types) to use. If set, it takes precedence over all
        ``include_*`` invariant parameters, which are then ignored. Can be a name of
        a preset: ``"ecfp_invariants"``, ``"atom_pair_invariants"``,
        ``"topological_torsion_invariants"``, ``"rdkit_invariants"`` or
        ``"pharmacophoric_invariants"``. Alternatively, can be a list, tuple or set of
        component names, e.g. ``["atomic_number", "donor"]``, in any order. ``None``
        means that components are selected by ``include_*`` parameters. Default
        ``"rdkit_invariants"`` uses default RDKit fingerprint invariants. See Notes for
        all names.

    include_neighbor_count, include_pi_electrons, include_atom_type : bool, default=False
        Whether to use given atom pair invariant components: number of heavy atom
        neighbors, number of pi electrons, element type. Ignored if ``atom_invariants``
        is set.

    include_chirality : bool, default=False
        Whether to use given atom pair invariant component: chirality (CIP label).
        Ignored if ``atom_invariants`` is set.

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

    requires_conformers : bool = False
        This fingerprint uses only 2D molecular graphs and does not require conformers.

    See Also
    --------
    :class:`LayeredFingerprint` : Related fingerprint, but uses different atom and bond
        types to set multiple bits.

    Notes
    -----
    Atom invariants are selected either by ``atom_invariants``, or, if it is
    ``None``, by ``include_*`` parameters. By default, ``atom_invariants`` selects
    RDKit fingerprint invariants, which are not built from components, so all
    ``include_*`` parameters default to False. To select components with them, set
    ``atom_invariants=None``. For example, ``atom_invariants=None,
    include_atomic_number=True, include_donor=True`` uses atomic number and hydrogen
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

    References
    ----------
    .. [1] `Gregory Landrum
        "Fingerprints in the RDKit"
        UGM 2012
        <https://www.rdkit.org/UGM/2012/Landrum_RDKit_UGM.Fingerprints.Final.pptx.pdf>`_

    .. [2] `Daylight documentation
        "Fingerprints - Screening and Similarity"
        <https://www.daylight.com/dayhtml/doc/theory/theory.finger.html>`_

    .. [3] `Greg Landrum
        "Simulating count fingerprints"
        <https://greglandrum.github.io/rdkit-blog/posts/2021-07-06-simulating-counts.html>`_

    Examples
    --------
    >>> from skfp.fingerprints import RDKitFingerprint
    >>> smiles = ["O", "CC", "[C-]#N", "CC=O"]
    >>> fp = RDKitFingerprint()
    >>> fp
    RDKitFingerprint()

    >>> fp.transform(smiles)
    array([[0, 0, 0, ..., 0, 0, 0],
           [0, 0, 0, ..., 0, 0, 0],
           [0, 0, 0, ..., 0, 0, 0],
           [0, 0, 0, ..., 0, 0, 0]], shape=(4, 2048), dtype=uint8)
    """

    _parameter_constraints: dict = {
        **BaseFingerprintTransformer._parameter_constraints,
        **ATOM_INVARIANTS_PARAMETER_CONSTRAINTS,
        "use_pharmacophoric_invariants": ["boolean"],
        "fp_size": [Interval(Integral, 1, None, closed="left")],  # pyright: ignore[reportAbstractUsage]
        "min_path": [Interval(Integral, 1, None, closed="left")],  # pyright: ignore[reportAbstractUsage]
        "max_path": [Interval(Integral, 1, None, closed="left")],  # pyright: ignore[reportAbstractUsage]
        "use_bond_order": ["boolean"],
        "num_bits_per_feature": [Interval(Integral, 1, None, closed="left")],  # pyright: ignore[reportAbstractUsage]
        "linear_paths_only": ["boolean"],
        "count_simulation": ["boolean"],
    }
    _default_atom_invariants = RDKIT_INVARIANTS_PRESET

    def __init__(
        self,
        fp_size: int = 2048,
        min_path: int = 1,
        max_path: int = 7,
        use_pharmacophoric_invariants: bool = False,
        use_bond_order: bool = True,
        num_bits_per_feature: int = 2,
        linear_paths_only: bool = False,
        count_simulation: bool = False,
        count: bool = False,
        atom_invariants: str | Collection[str] | None = "rdkit_invariants",
        include_neighbor_count: bool = False,
        include_pi_electrons: bool = False,
        include_atom_type: bool = False,
        include_chirality: bool = False,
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
            count=count,
            sparse=sparse,
            n_jobs=n_jobs,
            batch_size=batch_size,
            verbose=verbose,
        )
        self.fp_size = fp_size
        self.min_path = min_path
        self.max_path = max_path
        self.use_pharmacophoric_invariants = use_pharmacophoric_invariants
        self.use_bond_order = use_bond_order
        self.num_bits_per_feature = num_bits_per_feature
        self.linear_paths_only = linear_paths_only
        self.count_simulation = count_simulation
        self.atom_invariants = atom_invariants
        self.include_neighbor_count = include_neighbor_count
        self.include_pi_electrons = include_pi_electrons
        self.include_atom_type = include_atom_type
        self.include_chirality = include_chirality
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
        if self.max_path < self.min_path:
            raise InvalidParameterError(
                f"The max_path parameter of {self.__class__.__name__} must be "
                f"greater or equal to min_path, got: "
                f"min_path={self.min_path}, max_path={self.max_path}"
            )

    def transform(
        self, X: Sequence[str | Mol], copy: bool = False
    ) -> np.ndarray | csr_array:
        """
        Compute RDKit fingerprints.

        Parameters
        ----------
        X : {sequence of str or Mol}
            Sequence containing SMILES strings or RDKit ``Mol`` objects.

        copy : bool, default=False
            Whether to copy input data.

        Returns
        -------
        X : {ndarray, sparse matrix} of shape (n_samples, self.fp_size)
            Transformed data.
        """
        return super().transform(X, copy=copy)

    def _calculate_fingerprint(self, X: Sequence[str | Mol]) -> np.ndarray | csr_array:
        from rdkit.Chem.rdFingerprintGenerator import GetRDKitFPGenerator

        X = ensure_mols(X)

        # RDKit objects are created here, in the worker, since they can't be pickled
        invariants = self._get_atom_invariants()

        gen = GetRDKitFPGenerator(
            fpSize=self.fp_size,
            minPath=self.min_path,
            maxPath=self.max_path,
            atomInvariantsGenerator=invariants.generator,
            useBondOrder=self.use_bond_order,
            numBitsPerFeature=self.num_bits_per_feature,
            branchedPaths=not self.linear_paths_only,
            countSimulation=self.count_simulation,
        )

        fp_func = (
            gen.GetCountFingerprintAsNumPy if self.count else gen.GetFingerprintAsNumPy
        )
        fps = [fp_func(mol, **invariants.fingerprint_kwargs(mol)) for mol in X]

        dtype = np.uint32 if self.count else np.uint8
        fps_arr = np.array(fps, dtype=dtype)
        return csr_array(fps_arr) if self.sparse else fps_arr
