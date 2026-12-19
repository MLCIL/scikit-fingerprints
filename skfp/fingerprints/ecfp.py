from collections.abc import Collection, Sequence
from numbers import Integral

import numpy as np
from rdkit.Chem import Mol
from scipy.sparse import csr_array
from sklearn.utils._param_validation import Interval

from skfp.bases import BaseFingerprintTransformer
from skfp.fingerprints._atom_invariants import (
    ATOM_INVARIANT_COMPONENTS,
    ATOM_INVARIANTS_PARAMETER_CONSTRAINTS,
    AtomInvariantsMixin,
)
from skfp.utils import ensure_mols


class ECFPFingerprint(AtomInvariantsMixin, BaseFingerprintTransformer):
    """
    Extended Connectivity FingerPrint (ECFP).

    The implementation uses RDKit. This is a hashed fingerprint [1]_, where
    fragments are computed based on circular substructures around each atom.
    Also known as Morgan fingerprint.

    Subgraphs are created around each atom with increasing radius, starting
    with just an atom itself. In each iteration, it is increased by another
    atom (one "hop" on the graph). Each subgraph during iteration is hashed,
    and the resulting hashes are folded to the ``fp_size`` length.

    Each subgraph gets an identifier based on atom types in its radius, which is
    then hashed. Atom types (invariants) by default are based on Daylight invariants:

    - atomic number
    - total degree (number of neighbors, including hydrogens)
    - total number of bound hydrogens
    - formal charge
    - difference between atomic mass and standard atomic weight (isotope)
    - whether it is a part of a ring

    Alternatively, pharmacophoric invariants can be used, representing functional
    class of atoms, resulting in FCFP (Functional Circular FingerPrint) fingerprints.
    Any other combination of invariant components can also be used, see Notes.

    Parameters
    ----------
    fp_size : int, default=2048
        Size of output vectors, i.e. number of bits for each fingerprint. Must be
        positive.

    radius : int, default=2
        Number of iterations performed, i.e. maximum radius of resulting subgraphs.
        Another common notation uses diameter, therefore ECFP4 has radius 2.

    use_pharmacophoric_invariants : bool, default=False
        Whether to use pharmacophoric invariants (atom types) instead of default ones.
        They are: Donor, Acceptor, Aromatic, Halogen, Basic, Acidic. This results in
        FCFP (Functional Connectivity FingerPrint) fingerprint.

        If True, ``include_*`` invariant parameters are ignored.

        .. deprecated:: 2.2.0
            Use ``atom_invariants="pharmacophoric_invariants"`` instead.

    include_chirality : bool, default=False
        Whether to include chirality information when computing subgraphs. This uses
        RDKit chirality handling for Morgan fingerprints, which works with any atom
        invariants. Note that this is not the ``chirality`` atom invariant component,
        which can be selected with ``atom_invariants``.

    use_bond_types : bool, default=True
        Whether to use bond types (single, double, triple, aromatic) when computing
        subgraphs.

    include_ring_membership : bool, default=True
        Whether to use ring membership as an atom invariant component. Ignored if
        ``atom_invariants`` is set.

    count_simulation : bool, default=False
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

    include_neighbor_count, include_pi_electrons, include_atom_type : bool, default=False
        Whether to use given atom pair invariant components: number of heavy atom
        neighbors, number of pi electrons, element type. Ignored if ``atom_invariants``
        is set.

    include_donor, include_acceptor, include_aromatic : bool, default=False
        Whether to use given pharmacophoric invariant components: hydrogen bond donor,
        hydrogen bond acceptor, aromatic atom. Ignored if ``atom_invariants`` is set.

    include_halogen, include_basic, include_acidic : bool, default=False
        Whether to use given pharmacophoric invariant components: halogen, basic atom,
        acidic atom. Ignored if ``atom_invariants`` is set.

    include_atomic_number, include_total_degree, include_total_hydrogens : bool, default=True
        Whether to use given ECFP invariant components: atomic number, total degree,
        total number of hydrogens. Ignored if ``atom_invariants`` is set.

    include_formal_charge, include_mass_difference : bool, default=True
        Whether to use given ECFP invariant components: formal charge, difference
        between atomic mass and standard atomic weight. Ignored if ``atom_invariants``
        is set.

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
        Number of output features. Equal to ``fp_size``.

    requires_conformers : bool = False
        This fingerprint uses only 2D molecular graphs and does not require conformers.

    See Also
    --------
    :class:`SECFPFingerprint` : Related fingerprint, which additionally uses shortest paths
        between atoms like Atom Pair fingerprint.

    :class:`MHFPFingerprint` : Related fingerprint, which uses MinHash to perform hashing
        and can compute raw hashes, instead of folded vectors.

    Notes
    -----
    Atom invariants are selected either by ``atom_invariants``, or, if it is
    ``None``, by ``include_*`` parameters. Their defaults select default ECFP
    invariants. ``atom_invariants`` takes precedence, and if it is set,
    ``include_*`` invariant parameters are ignored. For example,
    ``include_ring_membership=False`` uses default ECFP invariants without ring
    membership.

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
    .. [1] `David Rogers and Mathew Hahn
        "Extended-Connectivity Fingerprints"
        J. Chem. Inf. Model. 2010, 50, 5, 742-754
        <https://pubs.acs.org/doi/10.1021/ci100050t>`_

    .. [2] `Gregory Landrum
        "Simulating count fingerprints"
        <https://greglandrum.github.io/rdkit-blog/posts/2021-07-06-simulating-counts.html>`_

    Examples
    --------
    >>> from skfp.fingerprints import ECFPFingerprint
    >>> smiles = ["O", "CC", "[C-]#N", "CC=O"]
    >>> fp = ECFPFingerprint()
    >>> fp
    ECFPFingerprint()

    >>> fp.transform(smiles)
    array([[0, 0, 0, ..., 0, 0, 0],
           [0, 0, 0, ..., 0, 0, 0],
           [0, 0, 0, ..., 0, 0, 0],
           [0, 0, 0, ..., 0, 0, 0]], shape=(4, 2048), dtype=uint8)

    >>> fp = ECFPFingerprint(atom_invariants=["atomic_number", "donor", "acceptor"])
    >>> fp
    ECFPFingerprint(atom_invariants=['atomic_number', 'donor', 'acceptor'])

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
        "radius": [Interval(Integral, 0, None, closed="left")],  # pyright: ignore[reportAbstractUsage]
        "use_pharmacophoric_invariants": ["boolean"],
        "include_chirality": ["boolean"],
        "use_bond_types": ["boolean"],
        "count_simulation": ["boolean"],
    }

    # include_chirality has a different meaning here, see docstring
    _atom_invariant_flags = tuple(
        component for component in ATOM_INVARIANT_COMPONENTS if component != "chirality"
    )

    def __init__(
        self,
        fp_size: int = 2048,
        radius: int = 2,
        use_pharmacophoric_invariants: bool = False,
        include_chirality: bool = False,
        use_bond_types: bool = True,
        include_ring_membership: bool = True,
        count_simulation: bool = False,
        count: bool = False,
        atom_invariants: str | Collection[str] | None = None,
        include_neighbor_count: bool = False,
        include_pi_electrons: bool = False,
        include_atom_type: bool = False,
        include_donor: bool = False,
        include_acceptor: bool = False,
        include_aromatic: bool = False,
        include_halogen: bool = False,
        include_basic: bool = False,
        include_acidic: bool = False,
        include_atomic_number: bool = True,
        include_total_degree: bool = True,
        include_total_hydrogens: bool = True,
        include_formal_charge: bool = True,
        include_mass_difference: bool = True,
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
        self.radius = radius
        self.use_pharmacophoric_invariants = use_pharmacophoric_invariants
        self.include_chirality = include_chirality
        self.use_bond_types = use_bond_types
        self.include_ring_membership = include_ring_membership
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
        self.include_topological_torsion_correction = (
            include_topological_torsion_correction
        )
        self.explicit_default_invariants = explicit_default_invariants

    def transform(
        self, X: Sequence[str | Mol], copy: bool = False
    ) -> np.ndarray | csr_array:
        """
        Compute ECFP fingerprints.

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
        from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

        X = ensure_mols(X)

        # RDKit objects are created here, in the worker, since they can't be pickled
        invariants = self._get_atom_invariants()

        gen = GetMorganGenerator(
            fpSize=self.fp_size,
            radius=self.radius,
            atomInvariantsGenerator=invariants.generator,
            includeChirality=self.include_chirality,
            useBondTypes=self.use_bond_types,
            countSimulation=self.count_simulation,
        )

        fp_func = (
            gen.GetCountFingerprintAsNumPy if self.count else gen.GetFingerprintAsNumPy
        )
        fps = [fp_func(mol, **invariants.fingerprint_kwargs(mol)) for mol in X]

        dtype = np.uint32 if self.count else np.uint8
        fps_arr = np.array(fps, dtype=dtype)
        return csr_array(fps_arr) if self.sparse else fps_arr
