# ruff: noqa: INP001
import json
import re
from pathlib import Path

import numpy as np
import polars as pl
from mordred import Calculator, descriptors
from mordred._base.context import Context
from rdkit.Chem import Mol, MolFromSmiles

from skfp.preprocessing import ConformerGenerator
from tests.conftest import _load_test_data_smiles
from tests.fingerprints._optimized_mordred.information_content import _ISOTOPE_SMILES
from tests.fingerprints._optimized_mordred.mol_preprocess import (
    _INPUTS,
    _VARIANTS,
    _signature,
)
from tests.fingerprints.mordred_fp_parity import _DATIVE_BOND_SMILES, _DUMMY_ATOM_SMILES

"""
Generates reference values for MordredFingerprint tests with mordredcommunity, so that
the tests do not have to run it. Rerun after changing the test molecules, or when a new
RDKit version changes the descriptors:

uv run --extra mordredcommunity python -m scripts.generate_mordred_references
"""

NUM_MOLS_WITH_CONFORMERS = 100

TESTS_DIR = Path(__file__).resolve().parents[1] / "tests" / "fingerprints"
DESCRIPTORS_PATH = TESTS_DIR / "data" / "mordred_fp.parquet"
MOL_PREPROCESS_PATH = (
    TESTS_DIR / "_optimized_mordred" / "references" / "mol_preprocess.json"
)


def save_descriptors() -> None:
    """
    Save a row per molecule, with a column per descriptor, under Mordred's names and in
    its order. Molecules without conformers have null coordinates and NaN 3D descriptors.
    """
    smiles_3D = sorted(_load_test_data_smiles(), key=len)[:NUM_MOLS_WITH_CONFORMERS]
    smiles_2D = [*_DATIVE_BOND_SMILES, *_DUMMY_ATOM_SMILES, *_ISOTOPE_SMILES]

    mols_3D = ConformerGenerator().transform([MolFromSmiles(smi) for smi in smiles_3D])
    mols_2D = [MolFromSmiles(smi) for smi in smiles_2D]
    coordinates = [mol.GetConformer().GetPositions().tolist() for mol in mols_3D]

    calc = Calculator(descriptors, ignore_3D=False)
    values = np.array([calc(mol) for mol in [*mols_3D, *mols_2D]], dtype=np.float32)

    df_mols = pl.DataFrame(
        {
            "smiles": smiles_3D + smiles_2D,
            "coordinates": coordinates + [None] * len(smiles_2D),
        }
    )
    df_values = pl.DataFrame(values, schema=[str(d) for d in calc.descriptors])
    # statistics of 1826 columns would add 100 KB, and nothing uses them
    df_mols.hstack(df_values).write_parquet(DESCRIPTORS_PATH, statistics=False)


def save_preprocessed_mols() -> None:
    """Save atoms and bonds of the molecule variants Mordred computes descriptors on."""
    signatures = {
        name: [_signature(_preprocess(get_mol(), *variant)) for variant in _VARIANTS]
        for name, get_mol in _INPUTS.items()
    }
    text = json.dumps(signatures, indent=1)
    # keep each atom and bond in a single line
    text = re.sub(r"\[[^\[\]]+\]", lambda match: re.sub(r"\n\s*", "", match[0]), text)
    MOL_PREPROCESS_PATH.write_text(text + "\n", newline="\n")


def _preprocess(mol: Mol, explicit_hydrogens: bool, kekulize: bool) -> Mol:
    context = Context.from_query(
        mol, False, {explicit_hydrogens}, {kekulize}, -1, config={}
    )
    return context._mols[explicit_hydrogens, kekulize]


if __name__ == "__main__":
    save_descriptors()
    save_preprocessed_mols()
