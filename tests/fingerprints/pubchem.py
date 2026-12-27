import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_equal
from rdkit.Chem import AddHs, MolFromSmiles

from skfp.fingerprints import PubChemFingerprint


def test_pubchem_bit_fingerprint(smiles_list, mols_list):
    pubchem_fp = PubChemFingerprint(n_jobs=-1)
    X_skfp = pubchem_fp.transform(smiles_list)

    assert_equal(X_skfp.shape, (len(mols_list), 881))
    assert X_skfp.dtype == np.uint8
    assert np.all(np.isin(X_skfp, [0, 1]))


def test_pubchem_count_fingerprint(smiles_list, mols_list):
    pubchem_fp = PubChemFingerprint(count=True, n_jobs=-1)
    X_skfp = pubchem_fp.transform(smiles_list)

    assert_equal(X_skfp.shape, (len(mols_list), 757))
    assert X_skfp.dtype == np.uint32
    assert np.all(X_skfp >= 0)


def test_pubchem_sparse_bit_fingerprint(smiles_list, mols_list):
    pubchem_fp = PubChemFingerprint(sparse=True, n_jobs=-1)
    X_skfp = pubchem_fp.transform(smiles_list)

    assert_equal(X_skfp.shape, (len(mols_list), 881))
    assert X_skfp.dtype == np.uint8
    assert_allclose(X_skfp.data, 1)


def test_pubchem_sparse_count_fingerprint(smiles_list, mols_list):
    pubchem_fp = PubChemFingerprint(count=True, sparse=True, n_jobs=-1)
    X_skfp = pubchem_fp.transform(smiles_list)

    assert_equal(X_skfp.shape, (len(mols_list), 757))
    assert X_skfp.dtype == np.uint32
    assert np.all(X_skfp.data > 0)


def test_pubchem_patterns():
    pubchem_fp = PubChemFingerprint(count=True)
    mol = MolFromSmiles("[Na+].[Cl-]")
    counts = pubchem_fp._get_pubchem_fingerprint(mol)
    assert_equal(len(counts), 757)

    assert_equal(counts[0], 0)  # H
    assert_equal(counts[7], 1)  # Na
    assert_equal(counts[11], 1)  # Cl

    # no rings, no features other than Na and Cl
    assert_equal(counts.sum(), 2)


@pytest.mark.parametrize(
    "smiles, expected_num_hs",
    [
        ("CC", 6),  # implicit
        ("c1cc[nH]c1", 5),  # bracket
        ("C[NH3+]", 6),
        ("C[C@H](N)O", 7),
        ("[H]O[H]", 2),
        ("[H][H]", 2),  # graph atoms
        ("[2H]C([2H])[2H]", 4),
        ("[Na+].[Cl-]", 0),
    ],
)
def test_pubchem_hydrogen_count(smiles, expected_num_hs):
    mol = MolFromSmiles(smiles)
    X_count = PubChemFingerprint(count=True).transform([mol, AddHs(mol)])
    X_binary = PubChemFingerprint().transform([mol, AddHs(mol)])

    assert_equal(X_count[:, 0], expected_num_hs)

    # first four bits are hydrogen count thresholds
    expected_bits = [expected_num_hs >= threshold for threshold in (4, 8, 16, 32)]
    assert_equal(X_binary[:, :4], [expected_bits, expected_bits])


# bits downloaded from PubChem API
@pytest.mark.parametrize(
    "smiles, expected_ring_bits",
    [
        ("C1=CC=C2C=CC=CC2=C1", [178, 179, 185, 186, 248, 249, 255, 257, 259]),
        (
            "C1=CC=C2C(=C1)C=CN2",
            [143, 145, 146, 178, 179, 241, 243, 244, 255, 256, 257, 258, 259],
        ),
        ("C1CCC2CCCCC2C1", [178, 179, 185, 186, 248, 249]),
        (
            "C1=CC=C2C=C3C=CC=CC3=CC2=C1",
            [178, 179, 185, 186, 192, 193, 248, 249, 255, 257, 259, 261],
        ),
        ("C1=CC=C(C=C1)C2=CC=CC=C2", [178, 179, 185, 186, 255, 257]),
        ("C1CC2CCC1C2", [143, 144, 150, 151, 178, 179]),
        ("C1CC2=CC=CC=C2C1", [143, 144, 178, 179, 241, 242, 255]),
        ("C1CCC2(CC1)CCCCC2", [178, 179, 185, 186]),
        ("C1CCC=CC1", [178]),
        ("C1=CC=CC=C1", [178, 179, 255]),
        ("C1=CC=NC=C1", [178, 180, 181, 255, 256]),
    ],
)
def test_pubchem_ring_bits(smiles, expected_ring_bits):
    X = PubChemFingerprint().transform([smiles])
    ring_bits = np.flatnonzero(X[0, 115:263]) + 115
    assert_equal(ring_bits, expected_ring_bits)


@pytest.mark.parametrize(
    "smiles, num_aromatic_rings, num_hetero_aromatic_rings",
    [
        ("C1CCCCC1", 0, 0),
        ("c1ccccc1", 1, 0),
        ("c1ccncc1", 1, 1),
        ("c1ccc(cc1)-c1ccccc1", 2, 0),
        ("c1ccc2ccccc2c1", 3, 0),  # perimeter is also aromatic
        ("c1ccc2[nH]ccc2c1", 3, 2),
    ],
)
def test_pubchem_aromatic_rings(smiles, num_aromatic_rings, num_hetero_aromatic_rings):
    fp_count = PubChemFingerprint(count=True)
    names = fp_count.get_feature_names_out().tolist()
    counts = fp_count.transform([smiles])[0]
    bits = PubChemFingerprint().transform([smiles])[0, 255:263]

    assert counts[names.index("num_aromatic_rings")] == num_aromatic_rings
    assert counts[names.index("num_hetero_aromatic_rings")] == num_hetero_aromatic_rings

    # alternating aromatic and hetero-aromatic bits, for >= 1, 2, 3, 4 rings
    assert_equal(bits[::2], [num_aromatic_rings >= i for i in range(1, 5)])
    assert_equal(bits[1::2], [num_hetero_aromatic_rings >= i for i in range(1, 5)])


@pytest.mark.parametrize("fp", [PubChemFingerprint(), PubChemFingerprint(count=True)])
def test_pubchem_feature_names(fp):
    feature_names = fp.get_feature_names_out()
    assert isinstance(feature_names, np.ndarray)
    assert feature_names.dtype == object
    assert_equal(len(feature_names), fp.n_features_out)
    assert_equal(len(feature_names), len(set(feature_names)))

    assert feature_names[0].startswith("H")
    assert_equal(feature_names[-1], "Br[#6]1[#6](Br)[#6][#6][#6]1")


@pytest.mark.parametrize("count", [False, True])
def test_pubchem_set_params_count(count, smiles_list):
    # e.g. grid search changes parameters after initialization
    smiles_list = smiles_list[:20]
    fp = PubChemFingerprint(count=not count).set_params(count=count)
    assert_equal(
        fp.transform(smiles_list),
        PubChemFingerprint(count=count).transform(smiles_list),
    )
