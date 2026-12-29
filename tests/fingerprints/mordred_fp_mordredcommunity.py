import numpy as np
import polars as pl
import pytest
from numpy.testing import assert_allclose, assert_equal
from rdkit.Chem import Conformer, Mol

pytest.importorskip("mordred")

from mordred import Calculator

from skfp.fingerprints import MordredFingerprint
from skfp.fingerprints._mordred_implementations import mordred_community


def test_mordred_community_fingerprint(smallest_mols_reference):
    mordred_fp = MordredFingerprint(implementation="mordredcommunity", n_jobs=-1)
    X = mordred_fp.transform(smallest_mols_reference["smiles"].to_list())

    X_reference = _get_reference_values(smallest_mols_reference, mordred_fp)
    assert_allclose(X, X_reference, equal_nan=True, atol=1e-3)
    assert_equal(X.shape, (len(smallest_mols_reference), 1613))
    assert X.dtype == np.float32


def test_mordred_community_sparse_fingerprint(smallest_mols_reference):
    mordred_fp = MordredFingerprint(
        implementation="mordredcommunity", sparse=True, n_jobs=-1
    )
    X = mordred_fp.transform(smallest_mols_reference["smiles"].to_list())

    X_reference = _get_reference_values(smallest_mols_reference, mordred_fp)
    assert_allclose(X.toarray(), X_reference, equal_nan=True, atol=1e-3)
    assert_equal(X.shape, (len(smallest_mols_reference), 1613))
    assert X.dtype == np.float32


def test_mordred_community_3D_fingerprint(
    smallest_mols_reference, reference_mols_conformers
):
    mordred_fp = MordredFingerprint(
        use_3D=True, implementation="mordredcommunity", n_jobs=-1
    )
    X = mordred_fp.transform(reference_mols_conformers)

    X_reference = _get_reference_values(smallest_mols_reference, mordred_fp)
    assert_allclose(X, X_reference, equal_nan=True, atol=1e-2)
    assert_equal(X.shape, (len(reference_mols_conformers), 1826))
    assert X.dtype == np.float32


def test_mordred_community_3D_sparse_fingerprint(
    smallest_mols_reference, reference_mols_conformers
):
    mordred_fp = MordredFingerprint(
        use_3D=True, implementation="mordredcommunity", sparse=True, n_jobs=-1
    )
    X = mordred_fp.transform(reference_mols_conformers)

    X_reference = _get_reference_values(smallest_mols_reference, mordred_fp)
    assert_allclose(X.toarray(), X_reference, equal_nan=True, atol=1e-2)
    assert_equal(X.shape, (len(reference_mols_conformers), 1826))
    assert X.dtype == np.float32


def test_mordred_community_3D_without_conformers(smallest_mols_list):
    mordred_fp = MordredFingerprint(use_3D=True, implementation="mordredcommunity")

    with pytest.raises(TypeError, match="must have at least one conformation"):
        mordred_fp.transform(smallest_mols_list)


def test_mordred_community_3D_uses_the_conf_id_conformer(
    smallest_mols_reference, reference_mols_conformers
):
    # reference conformer as the second one, after a stretched one
    mol = Mol(reference_mols_conformers[-1])
    reference_conformer = Conformer(mol.GetConformer())
    mol.GetConformer().SetPositions(2 * reference_conformer.GetPositions())
    mol.SetIntProp("conf_id", mol.AddConformer(reference_conformer, assignId=True))

    mordred_fp = MordredFingerprint(use_3D=True, implementation="mordredcommunity")
    X = mordred_fp.transform([mol])

    X_reference = _get_reference_values(smallest_mols_reference[-1], mordred_fp)
    assert_allclose(X, X_reference, equal_nan=True, atol=1e-2)


def test_mordred_community_feature_names(mordred_reference):
    mordred_fp = MordredFingerprint(implementation="mordredcommunity")
    feature_names = mordred_fp.get_feature_names_out()

    assert_equal(len(feature_names), mordred_fp.n_features_out)
    assert_equal(len(feature_names), len(set(feature_names)))

    names_reference = [c for c in mordred_reference.columns if c in feature_names]
    assert_equal(feature_names, names_reference)


def test_mordred_community_3D_feature_names(mordred_reference):
    mordred_fp = MordredFingerprint(use_3D=True, implementation="mordredcommunity")
    feature_names = mordred_fp.get_feature_names_out()

    assert_equal(len(feature_names), mordred_fp.n_features_out)
    assert_equal(len(feature_names), len(set(feature_names)))

    names_reference = mordred_reference.drop("smiles", "coordinates").columns
    assert_equal(feature_names, names_reference)


def test_mordred_community_passes_timeout(monkeypatch):
    calculator_kwargs = []

    def calculator_spy(*args, **kwargs):
        calculator_kwargs.append(kwargs)
        return Calculator(*args, **kwargs)

    monkeypatch.setattr(mordred_community, "Calculator", calculator_spy)
    mordred_fp = MordredFingerprint(implementation="mordredcommunity", timeout=5.0)
    mordred_fp.transform(["CCO"])

    assert calculator_kwargs
    assert all(kwargs["config"] == {"timeout": 5.0} for kwargs in calculator_kwargs)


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


def _get_reference_values(
    reference: pl.DataFrame, mordred_fp: MordredFingerprint
) -> np.ndarray:
    return reference.select(mordred_fp.get_feature_names_out().tolist()).to_numpy()
