import importlib
import sys
from types import ModuleType

import numpy as np
import pytest
from numpy.testing import assert_equal
from rdkit.Chem import AddHs, Mol, MolFromSmiles
from rdkit.Chem.AllChem import EmbedMultipleConfs

from skfp.fingerprints import MordredFingerprint

"""
Tests of the wrapper around mordredcommunity, with a fake in place of the library.
"""

_WRAPPER_MODULE = "skfp.fingerprints._mordred_implementations.mordred_community"


class FakeDescriptor:
    """Like in Mordred, descriptors are objects, with names given by ``str()``."""

    def __init__(self, name: str):
        self.name = name

    def __str__(self) -> str:  # noqa: D105
        return self.name


class FakeMissing:
    """Like in Mordred, missing values are objects, which convert to NaN."""

    def __float__(self) -> float:  # noqa: D105
        return np.nan


class FakeCalculator:
    """
    Fake ``mordred.Calculator``, with the number of atoms and a missing value as 2D
    descriptors, and the first atom's X coordinate as a 3D one.
    """

    def __init__(self, descriptors: ModuleType, ignore_3D: bool, config: dict):
        assert descriptors.__name__ == "mordred.descriptors"
        names = ["nAtom", "missing"] if ignore_3D else ["nAtom", "missing", "x"]
        self.descriptors = [FakeDescriptor(name) for name in names]
        self.ignore_3D = ignore_3D
        self.config = config

    def __call__(self, mol: Mol, id: int = -1) -> list:  # noqa: A002, D102
        values: list = [mol.GetNumAtoms(), FakeMissing()]
        if not self.ignore_3D:
            values.append(mol.GetConformer(id).GetAtomPosition(0).x)
        return values


@pytest.fixture(autouse=True)
def fake_mordred(monkeypatch):
    mordred = ModuleType("mordred")
    vars(mordred).update(
        Calculator=FakeCalculator, descriptors=ModuleType("mordred.descriptors")
    )
    monkeypatch.setitem(sys.modules, "mordred", mordred)

    # import the wrapper again with the fake, and restore the previous state afterwards
    monkeypatch.setitem(sys.modules, _WRAPPER_MODULE, None)
    del sys.modules[_WRAPPER_MODULE]
    importlib.import_module(_WRAPPER_MODULE)


@pytest.mark.parametrize("sparse", [False, True])
def test_mordred_community_fingerprint(sparse):
    mordred_fp = MordredFingerprint(implementation="mordredcommunity", sparse=sparse)
    X = mordred_fp.transform(["CCO", "c1ccccc1"])

    assert X.dtype == np.float32
    X = X.toarray() if sparse else X
    assert_equal(X, [[3, np.nan], [6, np.nan]])


def test_mordred_community_3D_without_conformers(smallest_mols_list):
    mordred_fp = MordredFingerprint(use_3D=True, implementation="mordredcommunity")

    with pytest.raises(TypeError, match="must have at least one conformation"):
        mordred_fp.transform(smallest_mols_list)


@pytest.mark.parametrize("conf_id", [0, 1])
def test_mordred_community_3D_uses_the_conf_id_conformer(conf_id):
    mol = AddHs(MolFromSmiles("CC(C)Cc1ccc(cc1)C(C)C(=O)O"))
    EmbedMultipleConfs(mol, numConfs=2, randomSeed=42)
    mol.SetIntProp("conf_id", conf_id)
    mordred_fp = MordredFingerprint(use_3D=True, implementation="mordredcommunity")
    X = mordred_fp.transform([mol])

    expected_x = mol.GetConformer(conf_id).GetAtomPosition(0).x
    assert_equal(X, np.array([[mol.GetNumAtoms(), np.nan, expected_x]], np.float32))


@pytest.mark.parametrize(
    "use_3D, expected_names",
    [(False, ["nAtom", "missing"]), (True, ["nAtom", "missing", "x"])],
)
def test_mordred_community_feature_names(use_3D, expected_names):
    mordred_fp = MordredFingerprint(use_3D=use_3D, implementation="mordredcommunity")

    assert_equal(mordred_fp.get_feature_names_out(), expected_names)


def test_mordred_community_passes_timeout():
    mordred_fp = MordredFingerprint(implementation="mordredcommunity", timeout=5.0)
    mordred_fp.transform(["CCO"])

    calculator = mordred_fp._implementation._calculator  # type: ignore[attr-defined]
    assert calculator.config == {"timeout": 5.0}


def test_mordred_community_warns_about_max_ring_system_rank():
    mordred_fp = MordredFingerprint(
        implementation="mordredcommunity", max_ring_system_rank=30
    )
    with pytest.warns(UserWarning, match="max_ring_system_rank is only used"):
        mordred_fp.transform(["CCO"])


def test_mordred_community_warns_about_max_num_cycles():
    mordred_fp = MordredFingerprint(
        implementation="mordredcommunity", max_num_cycles=30
    )
    with pytest.warns(UserWarning, match="max_num_cycles is only used"):
        mordred_fp.transform(["CCO"])
