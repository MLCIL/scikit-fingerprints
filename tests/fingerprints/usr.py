import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_equal
from rdkit.Chem import AddHs, MolFromSmiles
from rdkit.Chem.PropertyMol import PropertyMol
from rdkit.Chem.rdMolDescriptors import GetUSR

from skfp.fingerprints import USRFingerprint


@pytest.fixture
def mols_conformers_3_plus_atoms(mols_conformers_list):
    return [mol for mol in mols_conformers_list if mol.GetNumAtoms() >= 3]


def test_usr_bit_fingerprint(mols_conformers_3_plus_atoms):
    usr_fp = USRFingerprint()
    X_skfp = usr_fp.transform(mols_conformers_3_plus_atoms)

    X_rdkit = np.array(
        [
            GetUSR(mol, confId=mol.GetIntProp("conf_id"))
            for mol in mols_conformers_3_plus_atoms
        ]
    )

    assert_allclose(X_skfp, X_rdkit, atol=1e-3)
    assert_equal(X_skfp.shape, (len(mols_conformers_3_plus_atoms), 12))
    assert np.issubdtype(X_skfp.dtype, np.floating)


def test_usr_bit_fingerprint_transform_x_y(mols_conformers_3_plus_atoms):
    labels = np.arange(len(mols_conformers_3_plus_atoms))

    usr_fp = USRFingerprint()
    X_skfp, y_skfp = usr_fp.transform_x_y(mols_conformers_3_plus_atoms, labels)

    X_rdkit = [
        GetUSR(mol, confId=mol.GetIntProp("conf_id"))
        for mol in mols_conformers_3_plus_atoms
    ]
    y_rdkit = labels

    assert_allclose(X_skfp, X_rdkit, atol=1e-3)
    assert_equal(X_skfp.shape, (len(mols_conformers_3_plus_atoms), 12))
    assert np.issubdtype(X_skfp.dtype, np.floating)
    assert_equal(y_skfp, y_rdkit)


def test_usr_ignore_errors(mols_conformers_list, mols_conformers_3_plus_atoms):
    usr_fp = USRFingerprint(errors="ignore", n_jobs=-1)
    X_skfp = usr_fp.transform(mols_conformers_list)
    X_skfp_3_plus_atoms = usr_fp.transform(mols_conformers_3_plus_atoms)

    assert_allclose(X_skfp, X_skfp_3_plus_atoms)


def test_usr_copy(mols_conformers_3_plus_atoms):
    labels = np.ones(len(mols_conformers_3_plus_atoms))
    usr_fp = USRFingerprint(errors="ignore", n_jobs=-1)
    fps, labels_out = usr_fp.transform_x_y(
        mols_conformers_3_plus_atoms, labels, copy=True
    )

    assert_equal(labels, labels_out)
    assert labels is not labels_out


def test_usr_feature_names():
    usr_fp = USRFingerprint()
    feature_names = usr_fp.get_feature_names_out()

    assert_equal(len(feature_names), usr_fp.n_features_out)
    assert_equal(len(feature_names), len(set(feature_names)))

    assert_equal(feature_names[0], "centroid_dists_mean")
    assert_equal(
        feature_names[-1], "farthest_atom_from_farthest_to_centroid_cubic_root"
    )


def test_usr_missing_conformers_error_modes(mols_conformers_3_plus_atoms):
    good = mols_conformers_3_plus_atoms[0]
    no_conf = AddHs(MolFromSmiles("CCO"))
    failed_emb = PropertyMol(AddHs(MolFromSmiles("CCO")))
    failed_emb.SetIntProp("conf_id", -1)
    bad_conf_id = PropertyMol(good)
    bad_conf_id.SetIntProp("conf_id", 99)

    batch = [good, failed_emb, no_conf, bad_conf_id]
    y = np.array([10, 20, 30, 40])

    expected_good = USRFingerprint().transform([good])[0]

    with pytest.raises(TypeError, match="at least one conformation"):
        USRFingerprint(errors="raise").transform([good, failed_emb])

    for mode in ("NaN", "ignore"):
        with pytest.raises(TypeError, match="RDKit Mol objects"):
            USRFingerprint(errors=mode).transform(["CCO"])

    X_nan, y_nan = USRFingerprint(errors="NaN").transform_x_y(batch, y)
    assert_equal(X_nan.shape, (4, 12))
    assert_allclose(X_nan[0], expected_good)
    assert np.all(np.isnan(X_nan[1:]))
    assert_equal(y_nan, y)

    X_ign, y_ign = USRFingerprint(errors="ignore", n_jobs=-1).transform_x_y(batch, y)
    assert_equal(X_ign.shape, (1, 12))
    assert_allclose(X_ign[0], expected_good)
    assert_equal(y_ign, np.array([10]))

    X_empty, y_empty = USRFingerprint(errors="ignore").transform_x_y(
        [failed_emb, no_conf], np.array([1, 2])
    )
    assert_equal(X_empty.shape, (0, 12))
    assert_equal(y_empty.shape, (0,))
