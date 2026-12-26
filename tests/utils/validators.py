import numpy as np
import pytest
from numpy.testing import assert_array_equal
from rdkit.Chem import MolFromSmiles
from scipy.sparse import csr_array

from skfp.fingerprints import AtomPairFingerprint
from skfp.utils.validators import (
    ensure_binary_sparse_array,
    ensure_labels,
    ensure_mols,
    ensure_smiles,
    get_conf_id,
    require_atoms,
    require_mols,
    require_mols_with_conformations,
    require_strings,
)


def test_ensure_mols(mols_list):
    ensure_mols(mols_list)
    with pytest.raises(TypeError) as exc_info:
        ensure_mols(mols_list + [1])

    assert "Passed values must be RDKit Mol objects" in str(exc_info)


def test_ensure_mols_wrong_smiles():
    smiles_list = ["O", "O=N([O-])C1=C(CN=C1NCCSCc2ncccc2)Cc3ccccc3"]
    with pytest.raises(TypeError) as exc_info:
        ensure_mols(smiles_list)

    assert "Could not parse" in str(exc_info)
    assert "at index 1 as molecule" in str(exc_info)


def test_ensure_mols_valid_inchi():
    inchi_list = ["InChI=1S/H2O/h1H2", "InChI=1S/CH4/h1H4"]
    mols = ensure_mols(inchi_list)
    assert all(m is not None for m in mols)
    assert len(mols) == 2
    from rdkit.Chem import MolToSmiles

    smiles = [MolToSmiles(m) for m in mols]
    assert "O" in smiles
    assert "C" in smiles


def test_ensure_mols_invalid_inchi():
    inchi_list = ["InChI=1S/H2O/h1H2", "InChI=1S/invalid"]
    with pytest.raises(TypeError) as exc_info:
        ensure_mols(inchi_list)

    assert "Could not parse" in str(exc_info)
    assert "at index 1 as molecule" in str(exc_info)


def test_ensure_mols_in_fingerprint():
    smiles_list = ["O", "O=N([O-])C1=C(CN=C1NCCSCc2ncccc2)Cc3ccccc3"]
    fp = AtomPairFingerprint()
    with pytest.raises(TypeError) as exc_info:
        fp.transform(smiles_list)

    assert "Could not parse" in str(exc_info)
    assert "at index 1 as molecule" in str(exc_info)


def test_ensure_smiles(smiles_list):
    ensure_smiles(smiles_list)
    with pytest.raises(TypeError, match="Passed values must be SMILES strings"):
        ensure_smiles(smiles_list + [1])


def test_require_mols(mols_list):
    require_mols(mols_list)
    with pytest.raises(TypeError, match="Passed values must be RDKit Mol objects"):
        require_mols(mols_list + [1])


def test_require_strings(smiles_list):
    require_strings(smiles_list)
    with pytest.raises(TypeError, match="Passed values must be strings"):
        require_strings(smiles_list + [1])


def test_require_mols_with_conformations(mols_conformers_list, mols_list):
    require_mols_with_conformations(mols_conformers_list)
    with pytest.raises(TypeError) as exc_info:
        require_mols_with_conformations(mols_conformers_list + mols_list)
    assert "each must have at least one conformation" in str(exc_info)


def test_get_conf_id_from_property(mols_conformers_list):
    for mol in mols_conformers_list:
        assert get_conf_id(mol) == mol.GetIntProp("conf_id")


def test_get_conf_id_defaults_to_first_conformer():
    from rdkit.Chem import AddHs
    from rdkit.Chem.AllChem import EmbedMolecule

    mol = AddHs(MolFromSmiles("CCO"))
    EmbedMolecule(mol, randomSeed=0)
    assert not mol.HasProp("conf_id")
    assert get_conf_id(mol) == mol.GetConformer().GetId()


def test_get_conf_id_without_such_conformer():
    from rdkit.Chem import AddHs
    from rdkit.Chem.AllChem import EmbedMolecule

    mol = AddHs(MolFromSmiles("CCO"))
    EmbedMolecule(mol, randomSeed=0)
    mol.SetIntProp("conf_id", 5)

    with pytest.raises(ValueError, match=r"conf_id 5 names none .* ids are \[0\]"):
        get_conf_id(mol)


def test_get_conf_id_keeps_the_default_conformer_id():
    # ConformerGenerator(errors="ignore") sets -1 when embedding fails, and RDKit
    # reads it as the default conformer
    from rdkit.Chem import AddHs
    from rdkit.Chem.AllChem import EmbedMolecule

    mol = AddHs(MolFromSmiles("CCO"))
    EmbedMolecule(mol, randomSeed=0)
    mol.SetIntProp("conf_id", -1)

    assert get_conf_id(mol) == -1


@pytest.mark.parametrize(
    "min_atoms, only_explicit, expected_message",
    [
        (1, True, None),  # Basic case: 1 atom required, water has 1 explicit atom
        (
            2,
            True,
            "The molecule must have at least 2 atom(s)",
        ),  # Failure case: water has only 1 explicit atom
        (
            2,
            False,
            None,
        ),  # Special case: water has 3 atoms when counting implicit hydrogens
    ],
)
def test_require_atoms_decorator(min_atoms, only_explicit, expected_message):
    """Test the require_atoms decorator with different configurations."""

    # Create a decorated test function
    @require_atoms(min_atoms=min_atoms, only_explicit=only_explicit)
    def test_function(molecule):
        return True

    water_molecule = MolFromSmiles("O")

    if expected_message:
        with pytest.raises(ValueError) as exc_info:
            test_function(water_molecule)
        assert expected_message in str(exc_info.value)
    else:
        assert test_function(water_molecule) is True


@pytest.mark.parametrize(
    "X",
    [
        [[1, 0]],
        np.array([[1, 0]]),
        csr_array([[1, 0]]),
    ],
)
def test_ensure_binary_sparse_array(X):
    result = ensure_binary_sparse_array(X)

    assert isinstance(result, csr_array)
    assert_array_equal(result.toarray(), [[1, 0]])


@pytest.mark.parametrize(
    "X",
    [
        [[1, 2], [0, 1]],
        [[1, -1], [0, 1]],
        [[1, 0.5], [0, 1]],
    ],
)
def test_ensure_binary_sparse_array_invalid_input(X):
    with pytest.raises(ValueError, match="X must contain only binary values"):
        ensure_binary_sparse_array(X)


@pytest.mark.parametrize(
    "X",
    [
        csr_array(([1, 1], [0, 0], [0, 2]), shape=(1, 2)),
        csr_array(
            (np.ones(257, dtype=np.uint8), [0] * 257, [0, 257]),
            shape=(1, 2),
        ),
        csr_array(([1, 1], [1, 0], [0, 2]), shape=(1, 2)),
    ],
)
def test_ensure_binary_sparse_array_noncanonical(X):
    with pytest.raises(ValueError, match="X must be in canonical CSR format"):
        ensure_binary_sparse_array(X)


@pytest.mark.parametrize(
    "labels",
    [
        np.array(["active", "inactive"], dtype=object),
        np.array([np.nan, np.inf]),
        np.array([1]),
    ],
)
def test_ensure_labels(labels):
    X = ["O"] * len(labels)
    result = ensure_labels(X, labels)

    assert isinstance(result, np.ndarray)
    assert result.dtype == labels.dtype
    assert_array_equal(result, labels)


def test_ensure_labels_empty():
    with pytest.raises(ValueError, match="minimum of 1"):
        ensure_labels([], np.array([]))
