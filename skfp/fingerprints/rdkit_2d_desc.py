import json
import warnings
from collections.abc import Callable, Sequence
from functools import lru_cache
from numbers import Real
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, Mol
from scipy import stats
from scipy.sparse import csr_array
from sklearn.utils._param_validation import (
    Interval,
    InvalidParameterError,
    StrOptions,
)

from skfp.bases import BaseFingerprintTransformer
from skfp.utils import ensure_mols, no_rdkit_logs

_UNBRANCHED_ALKANE_PATTERN = Chem.MolFromSmarts("[R0;D2][R0;D2][R0;D2][R0;D2]")


@lru_cache(maxsize=1)
def _get_rdkit_2d_descriptors() -> list[tuple[str, Callable]]:
    names = RDKit2DDescriptorsFingerprint._descriptor_names

    functions = dict(Descriptors.descList)

    # Preserve the original descriptor definition used by descriptastorus.
    functions["fr_unbrch_alkane"] = lambda mol: len(
        mol.GetSubstructMatches(_UNBRANCHED_ALKANE_PATTERN, uniquify=True)
    )

    return [(name, functions[name]) for name in names]


@lru_cache(maxsize=1)
def _get_rdkit_2d_distributions() -> dict:
    path = Path(__file__).parent / "data" / "rdkit_2d_cdf_novartis.json"

    with path.open(encoding="utf-8") as file:
        return json.load(file)


@lru_cache(maxsize=1)
def _get_rdkit_2d_molpile_cdf() -> dict:
    path = Path(__file__).parent / "data" / "rdkit_2d_cdf_molpile.json"

    with path.open(encoding="utf-8") as file:
        data = json.load(file)

    return {
        name: (
            np.asarray(thresholds, dtype=np.float64),
            np.asarray(probabilities, dtype=np.float64),
        )
        for name, (thresholds, probabilities) in data.items()
    }


def _normalize_rdkit_2d(
    values: Sequence[float | None] | np.ndarray, feature_names: Sequence[str]
) -> np.ndarray:
    """Normalize RDKit 2D descriptors using the original CDF distributions."""
    distributions = _get_rdkit_2d_distributions()
    result = np.zeros(len(values), dtype=np.float64)

    for i, (name, value) in enumerate(zip(feature_names, values, strict=True)):
        dist_name, params, min_val, max_val = distributions[name]

        if value is None:
            continue

        dist = getattr(stats, dist_name)
        clipped = np.clip(value, min_val, max_val)

        normalized = dist.cdf(clipped, *params[:-2], loc=params[-2], scale=params[-1])

        result[i] = np.clip(normalized, 0.0, 1.0)

    return result


def _normalize_rdkit_2d_molpile(
    values: Sequence[float | None] | np.ndarray,
    feature_names: Sequence[str],
) -> np.ndarray:
    distributions = _get_rdkit_2d_molpile_cdf()
    result = np.zeros(len(values), dtype=np.float64)

    for i, (name, value) in enumerate(zip(feature_names, values, strict=True)):
        if value is None or np.isnan(value):
            continue

        thresholds, probabilities = distributions[name]
        index = np.searchsorted(thresholds, value, side="right") - 1

        if index >= 0:
            result[i] = probabilities[index]

    return result


class RDKit2DDescriptorsFingerprint(BaseFingerprintTransformer):
    """
    RDKit 2D descriptors fingerprint.

    The implementation uses RDKit, and follows descriptastorus [1]_. This fingerprint
    consists of 200 2D descriptors available in RDKit (almost all). List of all features
    is available in descriptastorus code and in the supplementary material of the
    original paper [2]_.

    Normalized variants use cumulative distribution function (CDF) normalization, as
    proposed in [2]_, resulting in values in range [0, 1]. Two sets of distributions
    are available:

    - ``"descriptastorus"`` - original parametric distributions from descriptastorus,
      fitted using ChEMBL molecules [3]_
    - ``"molpile"`` - empirical CDFs fitted to MolPILE dataset [4]_

    Typical correct values should be small, but it often results in NaN or infinity
    for some descriptors. Value clipping with ``clip_val`` parameter, feature selection,
    and/or imputation should be used.

    Parameters
    ----------
    normalized : bool, default=None
        Deprecated, use ``normalization`` instead. ``normalized=True`` is equivalent
        to ``normalization="descriptastorus"``.

    clip_val : float or None, default=2147483647
        Value to clip results at, both positive and negative ones.The default value is
        the maximal value of 32-bit integer, but should often be set lower, depending
        on the application. ``None`` means that no clipping is applied.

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

    normalization : {"none", "descriptastorus", "molpile"}, default="none"
        Which CDF normalization of descriptor values to use. ``"none"`` returns raw
        descriptor values. For ``"molpile"``, missing values (NaN) are set to zero.

    Attributes
    ----------
    n_features_out : int = 200
        Number of output features, size of fingerprints.

    requires_conformers : bool = False
        This fingerprint uses only 2D molecular graphs and does not require conformers.

    References
    ----------
    .. [1] Descriptastorus
        https://github.com/bp-kelley/descriptastorus

    .. [2] `Kevin Yang et al.
        "Analyzing Learned Molecular Representations for Property Prediction"
        Journal of Chemical Information and Modeling 59.8 (2019): 3370-3388
        <https://pubs.acs.org/doi/10.1021/acs.jcim.9b00237>`_

    .. [3] Descriptastorus normalized descriptors discussion
        https://github.com/bp-kelley/descriptastorus/issues/3

    .. [4] MolPILE dataset
        https://huggingface.co/datasets/scikit-fingerprints/MolPILE

    Examples
    --------
    >>> from skfp.fingerprints import RDKit2DDescriptorsFingerprint
    >>> smiles = ["O", "CC", "[C-]#N", "CC=O"]
    >>> fp = RDKit2DDescriptorsFingerprint()
    >>> fp
    RDKit2DDescriptorsFingerprint()

    >>> fp.transform(smiles)  # doctest: +SKIP
    array([[ 1.00000000e+00,  0.00000000e+00,  ...  0.00000000e+00,  3.27747673e-01]
           [ 1.00000000e+00,  1.00000000e+00,  ...  0.00000000e+00,  3.72785568e-01]
           [ 1.00000000e+00,  3.00000000e+00,  ...  0.00000000e+00,  3.44374359e-01]
           [ 1.00000000e+00,  2.18749619e+00,  ...  0.00000000e+00,  3.55007619e-01]], dtype=float32)
    """

    _descriptor_names = [
        "BalabanJ",
        "BertzCT",
        "Chi0",
        "Chi0n",
        "Chi0v",
        "Chi1",
        "Chi1n",
        "Chi1v",
        "Chi2n",
        "Chi2v",
        "Chi3n",
        "Chi3v",
        "Chi4n",
        "Chi4v",
        "EState_VSA1",
        "EState_VSA10",
        "EState_VSA11",
        "EState_VSA2",
        "EState_VSA3",
        "EState_VSA4",
        "EState_VSA5",
        "EState_VSA6",
        "EState_VSA7",
        "EState_VSA8",
        "EState_VSA9",
        "ExactMolWt",
        "FpDensityMorgan1",
        "FpDensityMorgan2",
        "FpDensityMorgan3",
        "FractionCSP3",
        "HallKierAlpha",
        "HeavyAtomCount",
        "HeavyAtomMolWt",
        "Ipc",
        "Kappa1",
        "Kappa2",
        "Kappa3",
        "LabuteASA",
        "MaxAbsEStateIndex",
        "MaxAbsPartialCharge",
        "MaxEStateIndex",
        "MaxPartialCharge",
        "MinAbsEStateIndex",
        "MinAbsPartialCharge",
        "MinEStateIndex",
        "MinPartialCharge",
        "MolLogP",
        "MolMR",
        "MolWt",
        "NHOHCount",
        "NOCount",
        "NumAliphaticCarbocycles",
        "NumAliphaticHeterocycles",
        "NumAliphaticRings",
        "NumAromaticCarbocycles",
        "NumAromaticHeterocycles",
        "NumAromaticRings",
        "NumHAcceptors",
        "NumHDonors",
        "NumHeteroatoms",
        "NumRadicalElectrons",
        "NumRotatableBonds",
        "NumSaturatedCarbocycles",
        "NumSaturatedHeterocycles",
        "NumSaturatedRings",
        "NumValenceElectrons",
        "PEOE_VSA1",
        "PEOE_VSA10",
        "PEOE_VSA11",
        "PEOE_VSA12",
        "PEOE_VSA13",
        "PEOE_VSA14",
        "PEOE_VSA2",
        "PEOE_VSA3",
        "PEOE_VSA4",
        "PEOE_VSA5",
        "PEOE_VSA6",
        "PEOE_VSA7",
        "PEOE_VSA8",
        "PEOE_VSA9",
        "RingCount",
        "SMR_VSA1",
        "SMR_VSA10",
        "SMR_VSA2",
        "SMR_VSA3",
        "SMR_VSA4",
        "SMR_VSA5",
        "SMR_VSA6",
        "SMR_VSA7",
        "SMR_VSA8",
        "SMR_VSA9",
        "SlogP_VSA1",
        "SlogP_VSA10",
        "SlogP_VSA11",
        "SlogP_VSA12",
        "SlogP_VSA2",
        "SlogP_VSA3",
        "SlogP_VSA4",
        "SlogP_VSA5",
        "SlogP_VSA6",
        "SlogP_VSA7",
        "SlogP_VSA8",
        "SlogP_VSA9",
        "TPSA",
        "VSA_EState1",
        "VSA_EState10",
        "VSA_EState2",
        "VSA_EState3",
        "VSA_EState4",
        "VSA_EState5",
        "VSA_EState6",
        "VSA_EState7",
        "VSA_EState8",
        "VSA_EState9",
        "fr_Al_COO",
        "fr_Al_OH",
        "fr_Al_OH_noTert",
        "fr_ArN",
        "fr_Ar_COO",
        "fr_Ar_N",
        "fr_Ar_NH",
        "fr_Ar_OH",
        "fr_COO",
        "fr_COO2",
        "fr_C_O",
        "fr_C_O_noCOO",
        "fr_C_S",
        "fr_HOCCN",
        "fr_Imine",
        "fr_NH0",
        "fr_NH1",
        "fr_NH2",
        "fr_N_O",
        "fr_Ndealkylation1",
        "fr_Ndealkylation2",
        "fr_Nhpyrrole",
        "fr_SH",
        "fr_aldehyde",
        "fr_alkyl_carbamate",
        "fr_alkyl_halide",
        "fr_allylic_oxid",
        "fr_amide",
        "fr_amidine",
        "fr_aniline",
        "fr_aryl_methyl",
        "fr_azide",
        "fr_azo",
        "fr_barbitur",
        "fr_benzene",
        "fr_benzodiazepine",
        "fr_bicyclic",
        "fr_diazo",
        "fr_dihydropyridine",
        "fr_epoxide",
        "fr_ester",
        "fr_ether",
        "fr_furan",
        "fr_guanido",
        "fr_halogen",
        "fr_hdrzine",
        "fr_hdrzone",
        "fr_imidazole",
        "fr_imide",
        "fr_isocyan",
        "fr_isothiocyan",
        "fr_ketone",
        "fr_ketone_Topliss",
        "fr_lactam",
        "fr_lactone",
        "fr_methoxy",
        "fr_morpholine",
        "fr_nitrile",
        "fr_nitro",
        "fr_nitro_arom",
        "fr_nitro_arom_nonortho",
        "fr_nitroso",
        "fr_oxazole",
        "fr_oxime",
        "fr_para_hydroxylation",
        "fr_phenol",
        "fr_phenol_noOrthoHbond",
        "fr_phos_acid",
        "fr_phos_ester",
        "fr_piperdine",
        "fr_piperzine",
        "fr_priamide",
        "fr_prisulfonamd",
        "fr_pyridine",
        "fr_quatN",
        "fr_sulfide",
        "fr_sulfonamd",
        "fr_sulfone",
        "fr_term_acetylene",
        "fr_tetrazole",
        "fr_thiazole",
        "fr_thiocyan",
        "fr_thiophene",
        "fr_unbrch_alkane",
        "fr_urea",
        "qed",
    ]

    _parameter_constraints: dict = {
        **BaseFingerprintTransformer._parameter_constraints,
        "normalized": ["boolean", None],
        "normalization": [StrOptions({"none", "descriptastorus", "molpile"})],
        "clip_val": [None, Interval(Real, 0, None, closed="left")],
    }

    def __init__(
        self,
        normalized: bool | None = None,
        clip_val: float = 2147483647,  # max int32 value
        sparse: bool = False,
        n_jobs: int | None = None,
        batch_size: int | None = None,
        verbose: int | dict = 0,
        normalization: str = "none",
    ):
        super().__init__(
            sparse=sparse,
            n_jobs=n_jobs,
            batch_size=batch_size,
            verbose=verbose,
        )
        self.normalized = normalized
        self.clip_val = clip_val

        self.normalization = normalization

    @property
    def n_features_out(self) -> int:
        """
        Number of output features, always 200.
        """
        return 200

    def _validate_params(self) -> None:
        super()._validate_params()
        if self.normalized is not None:
            if self.normalization != "none":
                raise InvalidParameterError(
                    f"Use either 'normalized' or 'normalization' parameter of "
                    f"{self.__class__.__name__}, not both, got: "
                    f"normalized={self.normalized}, "
                    f"normalization={self.normalization!r}"
                )
            warnings.warn(
                "The 'normalized' parameter is deprecated. Use 'normalization' instead.",
                FutureWarning,
                stacklevel=6,
            )

    def _resolve_normalization(self) -> str:
        """
        Combine deprecated ``normalized`` and ``normalization`` into a single
        normalization mode. Assumes parameters were already checked by
        ``_validate_params()``.
        """
        if self.normalized is None:
            return self.normalization
        else:
            return "descriptastorus" if self.normalized else "none"

    def get_feature_names_out(self, input_features=None) -> np.ndarray:  # noqa: ARG002  # noqa: ARG002
        """
        Get fingerprint output feature names. They correspond to RDKit function
        names for computing descriptors.

        Parameters
        ----------
        input_features : array-like of str or None, default=None
            Unused, kept for scikit-learn compatibility.

        Returns
        -------
        feature_names_out : ndarray of str objects
            RDKit 2D descriptor names.
        """
        feature_names = [name for name, _ in _get_rdkit_2d_descriptors()]
        return np.asarray(feature_names, dtype=object)

    def transform(
        self, X: Sequence[str | Mol], copy: bool = False
    ) -> np.ndarray | csr_array:
        """
        Compute fingerprints consisting of all RDKit 2D descriptors.

        Parameters
        ----------
        X : {sequence, array-like} of shape (n_samples,)
            Sequence containing SMILES strings or RDKit ``Mol`` objects.

        copy : bool, default=False
            Copy the input X or not.

        Returns
        -------
        X : {ndarray, sparse matrix} of shape (n_samples, 200)
            Array with fingerprints.
        """
        return super().transform(X, copy)

    def _calculate_fingerprint(self, X: Sequence[str | Mol]) -> np.ndarray | csr_array:
        mols = ensure_mols(X)
        descriptors = _get_rdkit_2d_descriptors()
        feature_names = [name for name, _ in descriptors]

        normalization = self._resolve_normalization()

        # turn off RDKit logs, since some descriptors do not use MorganGenerator
        # and generate a lot of warnings
        with no_rdkit_logs():
            results = []
            for mol in mols:
                raw_values = np.empty(len(descriptors), dtype=object)

                for i, (_, func) in enumerate(descriptors):
                    try:
                        raw_values[i] = func(mol)
                    except Exception:  # noqa: BLE001
                        raw_values[i] = None

                if normalization == "molpile":
                    values = _normalize_rdkit_2d_molpile(raw_values, feature_names)
                elif normalization == "descriptastorus":
                    values = _normalize_rdkit_2d(raw_values, feature_names)
                else:
                    values = np.asarray(raw_values, dtype=np.float64)

                results.append(values)

        # clip values to float32 range
        results = [np.clip(x, -self.clip_val, self.clip_val) for x in results]

        if self.sparse:
            return csr_array(results, dtype=np.float32)
        else:
            return np.array(results, dtype=np.float32)
