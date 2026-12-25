import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_equal
from rdkit.Chem import AddHs, MolFromSmiles
from rdkit.Chem.PropertyMol import PropertyMol
from rdkit.Chem.rdMolDescriptors import GetUSRCAT

from skfp.fingerprints import USRCATFingerprint


@pytest.fixture
def mols_conformers_3_plus_atoms(mols_conformers_list):
    # molecules with 1 or 2 atoms can be numerically unstable with WHIM
    return [mol for mol in mols_conformers_list if mol.GetNumAtoms() >= 3]


def test_usrcat_bit_fingerprint(mols_conformers_3_plus_atoms):
    usrcat_fp = USRCATFingerprint()
    X_skfp = usrcat_fp.transform(mols_conformers_3_plus_atoms)

    X_rdkit = np.array(
        [
            GetUSRCAT(mol, confId=mol.GetIntProp("conf_id"))
            for mol in mols_conformers_3_plus_atoms
        ]
    )

    assert_allclose(X_skfp, X_rdkit, atol=1e-3)
    assert_equal(X_skfp.shape, (len(mols_conformers_3_plus_atoms), 60))
    assert np.issubdtype(X_skfp.dtype, np.floating)


def test_usrcat_bit_fingerprint_transform_x_y(mols_conformers_3_plus_atoms):
    labels = np.arange(len(mols_conformers_3_plus_atoms))
    usrcat_fp = USRCATFingerprint()
    X_skfp, y_skfp = usrcat_fp.transform_x_y(mols_conformers_3_plus_atoms, labels)

    X_rdkit = [
        GetUSRCAT(mol, confId=mol.GetIntProp("conf_id"))
        for mol in mols_conformers_3_plus_atoms
    ]
    y_rdkit = labels

    assert_allclose(X_skfp, X_rdkit, atol=1e-3)
    assert_equal(X_skfp.shape, (len(mols_conformers_3_plus_atoms), 60))
    assert np.issubdtype(X_skfp.dtype, np.floating)
    assert_equal(y_skfp, y_rdkit)


def test_usrcat_ignore_errors(mols_conformers_list, mols_conformers_3_plus_atoms):
    usrcat_fp = USRCATFingerprint(errors="ignore", n_jobs=-1)
    X_skfp = usrcat_fp.transform(mols_conformers_list)
    X_skfp_3_plus_atoms = usrcat_fp.transform(mols_conformers_3_plus_atoms)

    assert_allclose(X_skfp, X_skfp_3_plus_atoms)


def test_usrcat_copy(mols_conformers_3_plus_atoms):
    labels = np.ones(len(mols_conformers_3_plus_atoms))
    usrcat_fp = USRCATFingerprint(errors="ignore", n_jobs=-1)
    fps, labels_out = usrcat_fp.transform_x_y(
        mols_conformers_3_plus_atoms, labels, copy=True
    )

    assert_equal(labels, labels_out)
    assert labels is not labels_out


def test_usrcat_feature_names():
    usrcat_fp = USRCATFingerprint()
    feature_names = usrcat_fp.get_feature_names_out()

    assert_equal(len(feature_names), usrcat_fp.n_features_out)
    assert_equal(len(feature_names), len(set(feature_names)))

    assert_equal(feature_names[0], "all_centroid_dists_mean")
    assert_equal(feature_names[12], "hydrophobic_centroid_dists_mean")
    assert_equal(feature_names[24], "aromatic_centroid_dists_mean")
    assert_equal(feature_names[36], "hydrogen_bond_donor_centroid_dists_mean")
    assert_equal(feature_names[48], "hydrogen_bond_acceptor_centroid_dists_mean")

    assert_equal(
        feature_names[11], "all_farthest_atom_from_farthest_to_centroid_cubic_root"
    )
    assert_equal(
        feature_names[23],
        "hydrophobic_farthest_atom_from_farthest_to_centroid_cubic_root",
    )
    assert_equal(
        feature_names[35], "aromatic_farthest_atom_from_farthest_to_centroid_cubic_root"
    )
    assert_equal(
        feature_names[47],
        "hydrogen_bond_donor_farthest_atom_from_farthest_to_centroid_cubic_root",
    )
    assert_equal(
        feature_names[59],
        "hydrogen_bond_acceptor_farthest_atom_from_farthest_to_centroid_cubic_root",
    )


def test_usrcat_missing_conformers_error_modes(mols_conformers_3_plus_atoms):
    good = mols_conformers_3_plus_atoms[0]
    no_conf = AddHs(MolFromSmiles("CCO"))
    failed_emb = PropertyMol(AddHs(MolFromSmiles("CCO")))
    failed_emb.SetIntProp("conf_id", -1)
    bad_conf_id = PropertyMol(good)
    bad_conf_id.SetIntProp("conf_id", 99)

    batch = [good, failed_emb, no_conf, bad_conf_id]
    y = np.array([10, 20, 30, 40])

    expected_good = USRCATFingerprint().transform([good])[0]

    with pytest.raises(TypeError, match="at least one conformation"):
        USRCATFingerprint(errors="raise").transform([good, failed_emb])

    for mode in ("NaN", "ignore"):
        with pytest.raises(TypeError, match="RDKit Mol objects"):
            USRCATFingerprint(errors=mode).transform(["CCO"])

    X_nan, y_nan = USRCATFingerprint(errors="NaN").transform_x_y(batch, y)
    assert_equal(X_nan.shape, (4, 60))
    assert_allclose(X_nan[0], expected_good)
    assert np.all(np.isnan(X_nan[1:]))
    assert_equal(y_nan, y)

    X_ign, y_ign = USRCATFingerprint(errors="ignore", n_jobs=-1).transform_x_y(batch, y)
    assert_equal(X_ign.shape, (1, 60))
    assert_allclose(X_ign[0], expected_good)
    assert_equal(y_ign, np.array([10]))

    X_empty, y_empty = USRCATFingerprint(errors="ignore").transform_x_y(
        [failed_emb, no_conf], np.array([1, 2])
    )
    assert_equal(X_empty.shape, (0, 60))
    assert_equal(y_empty.shape, (0,))
