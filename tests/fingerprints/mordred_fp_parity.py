import numpy as np
import pandas as pd
import polars as pl
import pytest
from numpy.testing import assert_allclose, assert_equal
from rdkit.Chem import AddHs, Conformer, Mol, MolFromSmiles

from skfp.fingerprints import MordredFingerprint
from skfp.fingerprints._optimized_mordred.descriptors.cpsa import FEATURE_NAMES_3D
from tests.fingerprints._optimized_mordred.utils import _MORDRED_NAMES

"""
Comparisons of the optimized implementation with mordredcommunity.

Reference values were generated with mordredcommunity 2.0.7 and RDKit 2026.3.5 by
scripts/generate_mordred_references.py, and stored at ./data/mordred_fp.parquet, with a
row per molecule and a column per descriptor. Conformers are stored there too, since
generated ones can differ between platforms and RDKit versions.
"""

# surface areas come from FreeSASA's Shrake-Rupley, with Mordred's radii but fewer
# test points per atom than Mordred's own, and differ by up to several percent, so
# the charged partial surface area descriptors built on them are compared in
# tests/fingerprints/_optimized_mordred/cpsa.py
_SURFACE_AREA_FEATURES = frozenset(FEATURE_NAMES_3D)

# Mordred counts a dative bond as single wherever it needs bond orders, and toward the
# valence of the atom it points to only
_DATIVE_BOND_SMILES = [
    "C[NH2]->[Cu]c1ccccc1",
    "CC(=O)->[Fe]",
    "N->[Pt](<-N)(Cl)Cl",
    "O=C1O->[Zn]<-OC(=O)C1",
    "c1ccncc1->[Ru](Cl)(Cl)<-n1ccccc1",
    "C[B](c1ccccc1)<-N",
    # donors next to an aromatic ring, whose ETA lone pairs depend on the dative bond
    # not adding to their valence
    "c1ccccc1[CH2]->[Cu]",
    "c1ccccc1[C](=O)->[Fe]",
]

# Mordred weights a dummy atom by its atomic number, 0
_DUMMY_ATOM_SMILES = ["*c1ccccc1", "*CC(=O)O", "C[Si](*)(C)C", "[*:1]CC[*:2]"]


@pytest.fixture(scope="module")
def smallest_mols_reference(mordred_reference) -> pl.DataFrame:
    return mordred_reference.filter(pl.col("coordinates").is_not_null())


def test_mordred_implementations_match(smallest_mols_reference):
    optimized_fp = MordredFingerprint(n_jobs=-1)
    X_optimized = optimized_fp.transform(smallest_mols_reference["smiles"].to_list())

    df_optimized, df_community = _arrays_to_dataframes(
        X_optimized, optimized_fp.get_feature_names_out(), smallest_mols_reference
    )
    features = _get_features_to_compare(df_optimized)
    assert_allclose(
        df_optimized[features],
        df_community[features],
        equal_nan=True,
        atol=1e-3,
        err_msg=_mismatched_features_msg(
            df_optimized[features], df_community[features], atol=1e-3
        ),
    )
    assert_equal(X_optimized.shape, (len(smallest_mols_reference), 1613))
    assert X_optimized.dtype == np.float32


def test_mordred_implementations_match_sparse(smallest_mols_reference):
    optimized_fp = MordredFingerprint(sparse=True, n_jobs=-1)
    X_optimized = optimized_fp.transform(
        smallest_mols_reference["smiles"].to_list()
    ).toarray()

    df_optimized, df_community = _arrays_to_dataframes(
        X_optimized, optimized_fp.get_feature_names_out(), smallest_mols_reference
    )
    features = _get_features_to_compare(df_optimized)
    assert_allclose(
        df_optimized[features],
        df_community[features],
        equal_nan=True,
        atol=1e-3,
        err_msg=_mismatched_features_msg(
            df_optimized[features], df_community[features], atol=1e-3
        ),
    )
    assert_equal(X_optimized.shape, (len(smallest_mols_reference), 1613))
    assert X_optimized.dtype == np.float32


def test_mordred_implementations_match_3D(smallest_mols_reference):
    mols = _get_mols_with_conformers(smallest_mols_reference)
    optimized_fp = MordredFingerprint(use_3D=True, n_jobs=-1)
    X_optimized = optimized_fp.transform(mols)

    df_optimized, df_community = _arrays_to_dataframes(
        X_optimized, optimized_fp.get_feature_names_out(), smallest_mols_reference
    )
    features = _get_features_to_compare(df_optimized, _SURFACE_AREA_FEATURES)
    assert_allclose(
        df_optimized[features],
        df_community[features],
        equal_nan=True,
        atol=1e-2,
        err_msg=_mismatched_features_msg(
            df_optimized[features], df_community[features], atol=1e-2
        ),
    )
    assert_equal(X_optimized.shape, (len(mols), 1826))
    assert X_optimized.dtype == np.float32


def test_mordred_implementations_match_3D_sparse(smallest_mols_reference):
    mols = _get_mols_with_conformers(smallest_mols_reference)
    optimized_fp = MordredFingerprint(use_3D=True, sparse=True, n_jobs=-1)
    X_optimized = optimized_fp.transform(mols).toarray()

    df_optimized, df_community = _arrays_to_dataframes(
        X_optimized, optimized_fp.get_feature_names_out(), smallest_mols_reference
    )
    features = _get_features_to_compare(df_optimized, _SURFACE_AREA_FEATURES)
    assert_allclose(
        df_optimized[features],
        df_community[features],
        equal_nan=True,
        atol=1e-2,
        err_msg=_mismatched_features_msg(
            df_optimized[features], df_community[features], atol=1e-2
        ),
    )
    assert_equal(X_optimized.shape, (len(mols), 1826))
    assert X_optimized.dtype == np.float32


def test_mordred_implementations_match_dative_bonds(mordred_reference):
    reference = mordred_reference.filter(pl.col("smiles").is_in(_DATIVE_BOND_SMILES))
    assert_equal(len(reference), len(_DATIVE_BOND_SMILES))

    optimized_fp = MordredFingerprint()
    X_optimized = optimized_fp.transform(reference["smiles"].to_list())

    df_optimized, df_community = _arrays_to_dataframes(
        X_optimized, optimized_fp.get_feature_names_out(), reference
    )
    features = _get_features_to_compare(df_optimized)
    assert_allclose(
        df_optimized[features],
        df_community[features],
        equal_nan=True,
        atol=1e-3,
        err_msg=_mismatched_features_msg(
            df_optimized[features], df_community[features], atol=1e-3
        ),
    )


def test_mordred_implementations_match_dummy_atoms(mordred_reference):
    reference = mordred_reference.filter(pl.col("smiles").is_in(_DUMMY_ATOM_SMILES))
    assert_equal(len(reference), len(_DUMMY_ATOM_SMILES))

    optimized_fp = MordredFingerprint()
    X_optimized = optimized_fp.transform(reference["smiles"].to_list())

    df_optimized, df_community = _arrays_to_dataframes(
        X_optimized, optimized_fp.get_feature_names_out(), reference
    )
    features = _get_features_to_compare(df_optimized)
    assert_allclose(
        df_optimized[features],
        df_community[features],
        equal_nan=True,
        atol=1e-3,
        err_msg=_mismatched_features_msg(
            df_optimized[features], df_community[features], atol=1e-3
        ),
    )


@pytest.mark.xfail(
    strict=False,
    reason="LogEE fixed in skfp, mordred-community reference is buggy "
    "(https://github.com/JacksonBurns/mordred-community/issues/24). The divergence "
    "is log(1 + 1/EE), so large-EE features still match within atol and xpass; "
    "not strict.",
)
def test_mordred_implementations_logee_diverges(smallest_mols_reference):
    optimized_fp = MordredFingerprint(n_jobs=-1)
    X_optimized = optimized_fp.transform(smallest_mols_reference["smiles"].to_list())

    df_optimized, df_community = _arrays_to_dataframes(
        X_optimized, optimized_fp.get_feature_names_out(), smallest_mols_reference
    )
    logee = [name for name in df_optimized.columns if "LogEE" in name]
    assert logee

    assert_allclose(df_optimized[logee], df_community[logee], equal_nan=True, atol=1e-3)


def test_mordred_implementations_feature_names_match(mordred_reference):
    optimized_fp = MordredFingerprint()
    feature_names_optimized = optimized_fp.get_feature_names_out()

    assert_equal(len(feature_names_optimized), optimized_fp.n_features_out)
    assert_equal(len(feature_names_optimized), len(set(feature_names_optimized)))

    # translated, since the optimized implementation exposes most features under
    # readable names instead of mordred's codes; both list the 2D descriptors in the
    # same order
    feature_names_optimized = [
        _MORDRED_NAMES.get(name, name) for name in feature_names_optimized
    ]
    feature_names_community = [
        name for name in mordred_reference.columns if name in feature_names_optimized
    ]
    assert_equal(feature_names_optimized, feature_names_community)


def test_mordred_implementations_3D_feature_names_match(mordred_reference):
    optimized_fp = MordredFingerprint(use_3D=True)
    feature_names_optimized = optimized_fp.get_feature_names_out()

    assert_equal(len(feature_names_optimized), optimized_fp.n_features_out)
    assert_equal(len(feature_names_optimized), len(set(feature_names_optimized)))

    # sets, since 3D descriptors are in a different order; translated, since the
    # optimized implementation exposes most features under readable names instead of
    # mordred's codes
    feature_names_optimized = {
        _MORDRED_NAMES.get(name, name) for name in feature_names_optimized
    }
    assert feature_names_optimized == set(mordred_reference.columns) - {
        "smiles",
        "coordinates",
    }


def test_mordred_names_mapping_is_one_to_one():
    # each optimized feature is compared with its own column of reference values
    assert len(set(_MORDRED_NAMES.values())) == len(_MORDRED_NAMES)


def _get_mols_with_conformers(reference: pl.DataFrame) -> list[Mol]:
    mols = []
    for smiles, coordinates in reference.select("smiles", "coordinates").iter_rows():
        mol = AddHs(MolFromSmiles(smiles))
        conformer = Conformer(mol.GetNumAtoms())
        conformer.SetPositions(np.array(coordinates))
        mol.SetIntProp("conf_id", mol.AddConformer(conformer))
        mols.append(mol)
    return mols


def _arrays_to_dataframes(
    X_optimized: np.ndarray,
    feature_names_optimized: np.ndarray,
    reference: pl.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    df_optimized = pd.DataFrame(X_optimized, columns=feature_names_optimized)
    X_community = reference.select(
        [_MORDRED_NAMES.get(name, name) for name in feature_names_optimized]
    ).to_numpy()
    df_community = pd.DataFrame(X_community, columns=feature_names_optimized)
    return df_optimized, df_community


def _get_features_to_compare(
    df_optimized: pd.DataFrame, excluded: frozenset[str] = frozenset()
) -> list[str]:
    # LogEE is our deliberate fix of an upstream formula, so it never matches
    return [
        name
        for name in df_optimized.columns
        if "LogEE" not in name and name not in excluded
    ]


def _mismatched_features_msg(
    df_optimized: pd.DataFrame, df_community: pd.DataFrame, atol: float
) -> str:
    # build an error message listing the feature names whose values
    # differ beyond the tolerance
    close = np.isclose(df_optimized, df_community, equal_nan=True, atol=atol).all(
        axis=0
    )
    mismatched_names = df_optimized.columns[~close]
    if mismatched_names.empty:
        return ""
    return "Mismatched feature names:\n" + "\n".join(mismatched_names)
