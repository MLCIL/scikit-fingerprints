import numpy as np
import pytest
from numpy.testing import assert_equal
from rdkit.Chem import MolFromSmiles
from rdkit.Chem.rdMolDescriptors import GetMACCSKeysFingerprint
from scipy.sparse import csr_array

from skfp.fingerprints import MACCSFingerprint


def test_maccs_bit_fingerprint(smiles_list, mols_list):
    maccs_fp = MACCSFingerprint(n_jobs=-1)
    X_skfp = maccs_fp.transform(smiles_list)
    X_rdkit = np.array([GetMACCSKeysFingerprint(mol) for mol in mols_list])

    assert_equal(X_skfp, X_rdkit[:, 1:])  # ignore first, all-zeros column
    assert_equal(X_skfp.shape, (len(smiles_list), 166))
    assert X_skfp.dtype == np.uint8
    assert np.all(np.isin(X_skfp, [0, 1]))


def test_maccs_count_fingerprint(smiles_list, mols_list):
    maccs_fp = MACCSFingerprint(count=True, n_jobs=-1)
    X_skfp = maccs_fp.transform(smiles_list)

    assert_equal(X_skfp.shape, (len(smiles_list), 153))
    assert X_skfp.dtype == np.uint32
    assert np.all(X_skfp >= 0)


def test_maccs_sparse_bit_fingerprint(smiles_list, mols_list):
    maccs_fp = MACCSFingerprint(sparse=True, n_jobs=-1)
    X_skfp = maccs_fp.transform(smiles_list)
    X_rdkit = csr_array([GetMACCSKeysFingerprint(mol) for mol in mols_list])

    assert_equal(X_skfp.data, X_rdkit.data)
    assert_equal(X_skfp.shape, (len(smiles_list), 166))
    assert X_skfp.dtype == np.uint8
    assert np.all(X_skfp.data == 1)


def test_maccs_sparse_count_fingerprint(smiles_list, mols_list):
    maccs_fp = MACCSFingerprint(count=True, sparse=True, n_jobs=-1)
    X_skfp = maccs_fp.transform(smiles_list)

    assert_equal(X_skfp.shape, (len(smiles_list), 153))
    assert X_skfp.dtype == np.uint32
    assert np.all(X_skfp.data >= 0)


def test_maccs_feature_names():
    # we check a few selected feature names
    maccs_fp = MACCSFingerprint()
    feature_names = maccs_fp.get_feature_names_out()

    assert_equal(len(feature_names), maccs_fp.n_features_out)

    assert_equal(feature_names[0], "ISOTOPE")
    assert_equal(feature_names[1], "atomic num >103")
    assert_equal(feature_names[2], "Group IVa,Va,VIa Rows 4-6 ")

    assert_equal(feature_names[-4], "6M Ring")
    assert_equal(feature_names[-3], "O")
    assert_equal(feature_names[-2], "Ring")
    assert_equal(feature_names[-1], "Fragments")


def test_maccs_count_feature_names():
    # we check a few selected feature names
    maccs_fp = MACCSFingerprint(count=True)
    feature_names = maccs_fp.get_feature_names_out()

    assert_equal(len(feature_names), maccs_fp.n_features_out)

    assert_equal(len(feature_names), len(set(feature_names)))

    assert_equal(feature_names[0], "fragments")
    assert_equal(feature_names[1], "N")
    assert_equal(feature_names[2], "O")
    assert_equal(feature_names[3], "F")

    assert_equal(feature_names[-3], "OC(C)C")
    assert_equal(feature_names[-2], "A!CH2!A")
    assert_equal(feature_names[-1], "NA(A)A")


def test_maccs_patterns():
    counts = MACCSFingerprint(count=True).transform(["[Na+].[Cl-]"])[0]

    assert_equal(counts[0], 2)  # fragments
    assert_equal(counts[1], 0)  # N
    assert_equal(counts[7], 1)  # Cl
    assert_equal(counts[15], 1)  # Na


@pytest.mark.parametrize(
    "smiles, expected_counts",
    [
        ("c1ccccc1", {"Aromatic Ring": 1}),
        ("c1ccncc1", {"Aromatic Ring": 1, "Heterocyclic atom": 1}),
        ("C1CCCCCCC1", {"8-membered ring or larger": 1}),
        ("CON", {"N-O": 1}),
        ("CC(N)N", {"NC(C)N": 1}),
    ],
)
def test_maccs_selected_counts(smiles, expected_counts):
    fp = MACCSFingerprint(count=True)
    counts = dict(
        zip(fp.get_feature_names_out(), fp.transform([smiles])[0], strict=True)
    )

    for name in [
        "Aromatic Ring",
        "Heterocyclic atom",
        "8-membered ring or larger",
        "N-O",
        "NC(C)N",
    ]:
        assert_equal(counts[name], expected_counts.get(name, 0), err_msg=name)


def test_maccs_bit_edge_cases():
    # untypical elements, isotopes, fragments, and small, large and fused rings
    smiles = [
        "C",
        "C.C.C",
        "[Rf]",
        "[U]",
        "[2H]C",
        "[H][H]",
        "C1CC1",
        "C1CCCCCCC1",
        "C1CCCCCCCCCCCCC1",
        "C1CCCCCCCCCCCCCC1",
        "c1ccc2ccccc2c1",
        "C1CC2CCC1CC2",
        "C12C3C4C1C5C2C3C45",
        # symmetric molecules, for keys with count thresholds
        "OO",
        "OOO",
        "OOOO",
        "NN.NN",
        "CC(C)C",
        "C1CCCCC1C1CCCCC1",
        "OCC(O)C(O)CO",
    ]
    X_skfp = MACCSFingerprint().transform(smiles)
    X_rdkit = np.array([GetMACCSKeysFingerprint(MolFromSmiles(smi)) for smi in smiles])
    assert_equal(X_skfp, X_rdkit[:, 1:])


@pytest.mark.parametrize("count", [False, True])
def test_maccs_set_params_count(count, smiles_list):
    # e.g. grid search changes parameters after initialization
    smiles_list = smiles_list[:20]
    fp = MACCSFingerprint(count=not count).set_params(count=count)
    assert_equal(
        fp.transform(smiles_list), MACCSFingerprint(count=count).transform(smiles_list)
    )
