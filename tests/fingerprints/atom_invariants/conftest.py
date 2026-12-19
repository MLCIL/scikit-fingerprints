import pytest
from rdkit.Chem import Mol

from tests.fingerprints.atom_invariants.utils import ALL_TEST_SMILES, parse_smiles


@pytest.fixture(scope="module")
def all_test_mols() -> list[Mol]:
    return [parse_smiles(smi) for smi in ALL_TEST_SMILES]
