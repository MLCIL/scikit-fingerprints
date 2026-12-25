import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_equal
from rdkit.Chem import AddHs, MolFromSmiles
from rdkit.Chem.PropertyMol import PropertyMol

from skfp.fingerprints import ElectroShapeFingerprint
from skfp.preprocessing import ConformerGenerator, MolFromSmilesTransformer


@pytest.fixture
def mols_conformers_3_plus_atoms(mols_conformers_list):
    # electroshape descriptor requires at least 3 atoms to work
    return [mol for mol in mols_conformers_list if mol.GetNumAtoms() >= 3]


def test_electroshape_bit_fingerprint(mols_conformers_3_plus_atoms):
    electroshape_fp = ElectroShapeFingerprint(n_jobs=-1)
    X_skfp = electroshape_fp.transform(mols_conformers_3_plus_atoms)

    assert_equal(X_skfp.shape, (len(mols_conformers_3_plus_atoms), 15))
    assert np.issubdtype(X_skfp.dtype, np.floating)
    assert not np.any(np.isnan(X_skfp))


def test_electroshape_bit_fingerprint_transform_x_y(mols_conformers_3_plus_atoms):
    y = np.arange(len(mols_conformers_3_plus_atoms))

    electroshape_fp = ElectroShapeFingerprint(n_jobs=-1)
    X_skfp, y_skfp = electroshape_fp.transform_x_y(mols_conformers_3_plus_atoms, y)

    assert_equal(X_skfp.shape, (len(mols_conformers_3_plus_atoms), 15))
    assert np.issubdtype(X_skfp.dtype, np.floating)
    assert not np.any(np.isnan(X_skfp))
    assert_equal(len(X_skfp), len(y_skfp))


def test_electroshape_charge_models(mols_conformers_3_plus_atoms):
    for charge_model in ["Gasteiger", "MMFF94", "formal"]:
        fp = ElectroShapeFingerprint(
            partial_charge_model=charge_model, charge_errors="zero"
        )
        fp.transform(mols_conformers_3_plus_atoms)


def test_mmff94_error():
    mols = ["[H]O[As]=O"]
    mols = MolFromSmilesTransformer().transform(mols)
    mols = ConformerGenerator().transform(mols)
    with pytest.raises(ValueError) as exc_info:
        ElectroShapeFingerprint(partial_charge_model="MMFF94").transform(mols)

    assert "Failed to compute at least one atom partial charge" in str(exc_info)

    # this, on the other hand, should not error
    ElectroShapeFingerprint(charge_errors="zero").transform(mols)


def test_electroshape_ignore_errors():
    organometallics = [
        "CCCC[Li]",
        "CC[Zn]CC",
        "C[Al](C)C",
        "CCCC[SnH](CCCC)CCCC",
    ]
    non_metallics = [
        "c1ccccc1",  # benzene
        "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O",  # ibuprofen
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",  # caffeine
        "c1ncccc1[C@@H]2CCCN2C",  # nicotine
        "OC2(C(c1ccc(OC)cc1)CN(C)C)CCCCC2",  # Venlafaxine
        "ClC1=CC2=C(N=C(NC)C[N+]([O-])=C2C3=CC=CC=C3)C=C1",  # Chlordiazepoxide
    ]
    all_smiles = organometallics + non_metallics
    all_mols = MolFromSmilesTransformer().transform(all_smiles)
    all_mols = ConformerGenerator().transform(all_mols)

    electroshape_fp = ElectroShapeFingerprint(errors="ignore", n_jobs=-1)
    X_skfp = electroshape_fp.transform(all_mols)

    assert_equal(len(X_skfp), len(all_mols))


def test_electroshape_transform_x_y(mols_conformers_3_plus_atoms):
    labels = np.ones(len(mols_conformers_3_plus_atoms))

    electroshape_fp = ElectroShapeFingerprint(n_jobs=-1)
    X_skfp, y_skfp = electroshape_fp.transform_x_y(mols_conformers_3_plus_atoms, labels)

    assert_equal(len(X_skfp), len(y_skfp))
    assert np.all(y_skfp == 1)


def test_electroshape_feature_names():
    electroshape_fp = ElectroShapeFingerprint()
    feature_names = electroshape_fp.get_feature_names_out()

    assert_equal(len(feature_names), electroshape_fp.n_features_out)
    assert_equal(len(feature_names), len(set(feature_names)))

    assert_equal(feature_names[0], "centroid_dists_mean")
    assert_equal(
        feature_names[-1], "centroid_lowest_partial_charge_skewness_cubic_root"
    )


def test_electroshape_missing_conformers_error_modes(mols_conformers_3_plus_atoms):
    good = mols_conformers_3_plus_atoms[0]
    no_conf = AddHs(MolFromSmiles("CCO"))
    failed_emb = PropertyMol(AddHs(MolFromSmiles("CCO")))
    failed_emb.SetIntProp("conf_id", -1)
    bad_conf_id = PropertyMol(good)
    bad_conf_id.SetIntProp("conf_id", 99)

    batch = [good, failed_emb, no_conf, bad_conf_id]
    y = np.array([10, 20, 30, 40])

    expected_good = ElectroShapeFingerprint().transform([good])[0]

    with pytest.raises(TypeError, match="at least one conformation"):
        ElectroShapeFingerprint(errors="raise").transform([good, failed_emb])

    for mode in ("NaN", "ignore"):
        with pytest.raises(TypeError, match="RDKit Mol objects"):
            ElectroShapeFingerprint(errors=mode).transform(["CCO"])

    X_nan, y_nan = ElectroShapeFingerprint(errors="NaN").transform_x_y(batch, y)
    assert_equal(X_nan.shape, (4, 15))
    assert_allclose(X_nan[0], expected_good)
    assert np.all(np.isnan(X_nan[1:]))
    assert_equal(y_nan, y)

    X_ign, y_ign = ElectroShapeFingerprint(errors="ignore", n_jobs=-1).transform_x_y(
        batch, y
    )
    assert_equal(X_ign.shape, (1, 15))
    assert_allclose(X_ign[0], expected_good)
    assert_equal(y_ign, np.array([10]))

    X_empty, y_empty = ElectroShapeFingerprint(errors="ignore").transform_x_y(
        [failed_emb, no_conf], np.array([1, 2])
    )
    assert_equal(X_empty.shape, (0, 15))
    assert_equal(y_empty.shape, (0,))
