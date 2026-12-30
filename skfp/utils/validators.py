import functools
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from rdkit.Chem import Mol, MolFromInchi, MolFromSmiles, MolToSmiles, RemoveHs
from rdkit.Chem.PropertyMol import PropertyMol
from scipy.sparse import csr_array
from sklearn.utils import check_array, check_consistent_length


def ensure_binary_sparse_array(
    X: list | np.ndarray | csr_array, *, ensure_min_samples: int = 1
) -> csr_array:
    """
    Convert input to a binary CSR sparse array and validate its values.
    """
    X = csr_array(
        check_array(X, accept_sparse="csr", ensure_min_samples=ensure_min_samples)
    )

    if not X.has_canonical_format:
        raise ValueError("X must be in canonical CSR format.")

    if np.any((X.data != 0) & (X.data != 1)):
        raise ValueError("X must contain only binary values.")

    return X


def ensure_mols(X: Sequence[Any]) -> list[Mol]:
    """
    Ensure that all input sequence elements are RDKit ``Mol`` objects. Requires
    all input elements to be of the same type: string (SMILES or InChI strings) or ``Mol``.
    In the case of SMILES or InChI strings, they are converted to RDKit ``Mol`` objects with
    default settings.
    """
    if not all(isinstance(x, (Mol, PropertyMol, str)) for x in X):
        types = {type(x) for x in X}
        raise TypeError(
            f"Passed values must be RDKit Mol objects, SMILES or InChI strings, got types: {types}"
        )

    if isinstance(X[0], str):
        parser = MolFromInchi if X[0].startswith("InChI=") else MolFromSmiles
        mols = [parser(x) for x in X]
    else:
        mols = list(X)

    if any(x is None for x in mols):
        idx = mols.index(None)
        raise TypeError(f"Could not parse '{X[idx]}' at index {idx} as molecule")

    return mols


def ensure_smiles(X: Sequence[Any]) -> list[str]:
    """
    Ensure that all input sequence elements are SMILES strings. Requires all input
    elements to be of the same type: string (SMILES strings) or ``Mol``. In the case of
    RDKit ``Mol`` objects, they are converted to SMILES strings with default settings.
    """
    if not all(isinstance(x, (Mol, PropertyMol, str)) for x in X):
        types = {type(x) for x in X}
        raise TypeError(f"Passed values must be SMILES strings, got types: {types}")

    X = [MolToSmiles(x) if isinstance(x, Mol) else x for x in X]
    return X


def require_mols(X: Sequence[Any]) -> None:
    """
    Check that all inputs are RDKit ``Mol`` objects, raises TypeError otherwise.
    """
    for idx, x in enumerate(X):
        if not isinstance(x, (Mol, PropertyMol)):
            raise TypeError(
                f"Passed values must be RDKit Mol objects, got type {type(x)} at index {idx}"
            )


def require_mols_with_conformations(X: Sequence[Any]) -> Sequence[Mol]:
    """
    Check that all inputs are RDKit ``Mol`` objects with at least one conformation,
    i.e. with 3D coordinates computed. Raises TypeError otherwise.
    """
    if not all(
        isinstance(x, (Mol, PropertyMol)) and x.GetNumConformers() >= 1 for x in X
    ):
        raise TypeError(
            "Passed data must be molecules (RDKit Mol objects) "
            "and each must have at least one conformation. "
            "You can use ConformerGenerator to add them."
        )
    return X


def get_conf_id(mol: Mol) -> int:
    """
    Get the conformer ID to use for 3D-based computations. Returns the value of the
    ``"conf_id"`` property if set, e.g. by ``ConformerGenerator``. Otherwise, returns
    the ID of the first available conformer, which RDKit sets automatically.

    Assumes that at least one conformation is available. Ensure this by calling
    require_mols_with_conformations(). Raises ValueError if ``"conf_id"`` names none
    of the conformers.
    """
    if not mol.HasProp("conf_id"):
        return mol.GetConformer().GetId()

    conf_id = mol.GetIntProp("conf_id")
    # a lookup by id is far cheaper than listing the conformers, and takes a negative
    # id as the default conformer, as the 3D computations do
    try:
        mol.GetConformer(conf_id)
    except ValueError:
        conf_ids = [conf.GetId() for conf in mol.GetConformers()]
        smiles = MolToSmiles(RemoveHs(mol, sanitize=False))
        raise ValueError(
            f"conf_id {conf_id} names none of the conformers of {smiles}, "
            f"whose ids are {conf_ids}"
        ) from None
    return conf_id


def require_strings(X: Sequence[Any]) -> None:
    """
    Check that all inputs are strings, raises TypeError otherwise.
    """
    for idx, x in enumerate(X):
        if not isinstance(x, str):
            raise TypeError(
                f"Passed values must be strings, got type {type(x)} at index {idx}"
            )


def require_atoms(min_atoms: int = 1, only_explicit=True) -> Callable:
    """
    Ensure molecule is nonempty or has at least min_atoms atoms.

    Used as a decorator for functions operating on a single molecule.
    Raises ValueError if conditions are not met.
    """

    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(mol: Mol, *args, **kwargs):
            if mol.GetNumAtoms(onlyExplicit=only_explicit) < min_atoms:
                raise ValueError(
                    f"The molecule must have at least {min_atoms} atom(s), "
                    f"{func.__name__} cannot be calculated."
                )
            return func(mol, *args, **kwargs)

        return wrapper

    return decorator


def ensure_labels(X, y) -> np.ndarray:
    """
    Convert labels to a 1D NumPy array and check that X and y have equal length.
    """
    y = check_array(
        y, dtype=None, ensure_2d=False, ensure_all_finite=False, ensure_min_samples=1
    )
    if y.ndim != 1:
        raise ValueError(f"Expected 1D target values, but got y with shape {y.shape}.")

    check_consistent_length(X, y)
    return y
