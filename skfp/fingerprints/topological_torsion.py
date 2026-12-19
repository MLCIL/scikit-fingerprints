from collections.abc import Collection, Sequence
from numbers import Integral

import numpy as np
from rdkit.Chem import Mol
from scipy.sparse import csr_array
from sklearn.utils._param_validation import Interval

from skfp.bases import BaseFingerprintTransformer
from skfp.fingerprints._atom_invariants import (
    ATOM_INVARIANT_PRESETS,
    ATOM_INVARIANTS_PARAMETER_CONSTRAINTS,
    AtomInvariantsMixin,
)
from skfp.utils import ensure_mols


class TopologicalTorsionFingerprint(AtomInvariantsMixin, BaseFingerprintTransformer):
    """
    Topological Torsion fingerprint.

    The implementation uses RDKit. This is a hashed fingerprint, where
    the hashed fragments are computed based on topological torsions [1]_.

    A topological torsion is defined as a linear sequence of consecutively bonded heavy (non-hydrogen):
    (atom 1 type)-(atom 2 type)-(atom 3 type)-(atom 4 type)

    Atom type takes into consideration:

    - atomic number
    - number of pi electrons
    - degree (number of bonds)

    This example of 4 atom path is the canonical version of topological torsion.
    The number of atoms can be adjusted (using ``torsion_atom_count`` parameter).

    Parameters
    ----------
    fp_size : int, default=2048
        Size of output vectors, i.e. number of bits for each fingerprint. Must be
        positive.

    torsion_atom_count : int, default=4
        The number of atoms to be included in the torsion.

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

    count_simulation : bool, default=True
        Whether to use count simulation for approximating feature counts [2]_.

    count : bool, default=False
        Whether to return binary (bit) features, or their counts.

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

    include_topological_torsion_correction : bool, default=True
        Whether to subtract 2 from atom pair invariant codes, as RDKit topological
        torsion fingerprint does. Not an atom invariant component, but an additional
        option for compatibility with RDKit. It has an effect only if any atom pair
        component is used. Ignored if ``atom_invariants`` is set. Since it is used by
        default, adding pharmacophoric components with ``include_*`` parameters, e.g.
        ``include_donor=True``, raises a warning and ignores the correction, unless
        this is set to False. See Notes.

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
    :class:`AtomPairFingerprint` : Related fingerprint, but uses 2 atoms and the distance between them.

    Notes
    -----
    Atom invariants are selected either by ``atom_invariants``, or, if it is
    ``None``, by ``include_*`` parameters. Their defaults select default topological
    torsion invariants. ``atom_invariants`` takes precedence, and if it is set,
    ``include_*`` invariant parameters are ignored. For example,
    ``include_atom_type=False`` uses default topological torsion invariants without
    element types.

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
    .. [1] `Ramaswamy Nilakantan, Norman Bauman, J. Scott Dixon, R. Venkataraghavan
        "Topological torsion: a new molecular descriptor for SAR applications. Comparison with other descriptors"
        J. Chem. Inf. Comput. Sci. 1987, 27, 82-85
        <https://pubs.acs.org/doi/10.1021/ci00054a008>`_

    .. [2] `Gregory Landrum
        "Simulating count fingerprints"
        RDKit blog 2021
        <https://greglandrum.github.io/rdkit-blog/posts/2021-07-06-simulating-counts.html>`_

    Examples
    --------
    >>> from skfp.fingerprints import TopologicalTorsionFingerprint
    >>> smiles = ["O", "CC", "[C-]#N", "CC=O"]
    >>> fp = TopologicalTorsionFingerprint()
    >>> fp
    TopologicalTorsionFingerprint()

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
        "torsion_atom_count": [Interval(Integral, 2, None, closed="left")],  # pyright: ignore[reportAbstractUsage]
        "use_pharmacophoric_invariants": ["boolean"],
        "count_simulation": ["boolean"],
    }

    # RDKit has no atom invariants generator for topological torsion invariants
    _builtin_atom_invariants = (
        ATOM_INVARIANT_PRESETS["topological_torsion_invariants"],
        ATOM_INVARIANT_PRESETS["topological_torsion_invariants"] | {"chirality"},
    )

    def __init__(
        self,
        fp_size: int = 2048,
        torsion_atom_count: int = 4,
        use_pharmacophoric_invariants: bool = False,
        include_chirality: bool = False,
        count_simulation: bool = True,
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
        include_topological_torsion_correction: bool = True,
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
        self.torsion_atom_count = torsion_atom_count
        self.use_pharmacophoric_invariants = use_pharmacophoric_invariants
        self.include_chirality = include_chirality
        self.count_simulation = count_simulation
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

    def transform(
        self, X: Sequence[str | Mol], copy: bool = False
    ) -> np.ndarray | csr_array:
        """
        Compute Topological Torsion fingerprints.

        Parameters
        ----------
        X : {sequence, array-like} of shape (n_samples,)
            Sequence containing SMILES strings or RDKit ``Mol`` objects.

        copy : bool, default=False
            Copy the input X or not.

        Returns
        -------
        X : {ndarray, sparse matrix} of shape (n_samples, self.fp_size)
            Array with fingerprints.
        """
        return super().transform(X, copy)

    def _calculate_fingerprint(self, X: Sequence[str | Mol]) -> np.ndarray | csr_array:
        from rdkit.Chem.rdFingerprintGenerator import GetTopologicalTorsionGenerator

        X = ensure_mols(X)

        # RDKit objects are created here, in the worker, since they can't be pickled
        invariants = self._get_atom_invariants()

        # RDKit includeChirality selects chiral built-in invariants, so it must match
        # whether chirality is a selected component
        include_chirality = invariants.uses_chirality

        gen = GetTopologicalTorsionGenerator(
            fpSize=self.fp_size,
            torsionAtomCount=self.torsion_atom_count,
            atomInvariantsGenerator=invariants.generator,
            includeChirality=include_chirality,
            countSimulation=self.count_simulation,
        )

        fp_func = (
            gen.GetCountFingerprintAsNumPy if self.count else gen.GetFingerprintAsNumPy
        )
        fps = [fp_func(mol, **invariants.fingerprint_kwargs(mol)) for mol in X]

        dtype = np.uint32 if self.count else np.uint8
        fps_arr = np.array(fps, dtype=dtype)
        return csr_array(fps_arr) if self.sparse else fps_arr
