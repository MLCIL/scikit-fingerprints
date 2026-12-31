# ruff: noqa: INP001
from pathlib import Path

import numpy as np
import polars as pl
from mordred import Calculator, descriptors
from rdkit.Chem import MolFromSmiles

from skfp.preprocessing import ConformerGenerator
from tests.conftest import _load_test_data_smiles
from tests.fingerprints.mordred_fp_parity import _DATIVE_BOND_SMILES, _DUMMY_ATOM_SMILES

"""
Generates reference values for MordredFingerprint tests with mordredcommunity. Rerun
after changing the test molecules, or when a new RDKit version changes the descriptors:

uv run --extra mordredcommunity python -m scripts.generate_mordred_references
"""

NUM_MOLS_WITH_CONFORMERS = 100

OUTPUT_PATH = Path(__file__).parents[1] / "tests/fingerprints/data/mordred_fp.parquet"


def save_reference_values() -> None:
    """
    Save a row per molecule, with a column per descriptor, under Mordred's names and in
    its order. Molecules without conformers have null coordinates and NaN 3D descriptors.
    """
    smiles_3D = sorted(_load_test_data_smiles(), key=len)[:NUM_MOLS_WITH_CONFORMERS]
    smiles_2D = [*_DATIVE_BOND_SMILES, *_DUMMY_ATOM_SMILES]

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
    df_mols.hstack(df_values).write_parquet(OUTPUT_PATH, statistics=False)


if __name__ == "__main__":
    save_reference_values()
