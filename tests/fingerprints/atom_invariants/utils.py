"""
Molecules, component names and helpers shared by atom invariant tests.
"""

from collections import Counter

from rdkit.Chem import Mol, MolFromSmiles
from rdkit.Chem.rdFingerprintGenerator import GetMorganAtomInvGen, GetMorganGenerator

from skfp.fingerprints import (
    AtomPairFingerprint,
    ECFPFingerprint,
    RDKitFingerprint,
    TopologicalTorsionFingerprint,
)
from skfp.fingerprints._atom_invariants import create_atom_invariants_function

FINGERPRINT_CLASSES = [
    ECFPFingerprint,
    AtomPairFingerprint,
    TopologicalTorsionFingerprint,
    RDKitFingerprint,
]

# preset equal to the default atom invariants of each fingerprint, RDKit
# fingerprint uses "rdkit_invariants" preset, which is not built from components
DEFAULT_ATOM_INVARIANT_PRESETS = {
    ECFPFingerprint: "ecfp_invariants",
    AtomPairFingerprint: "atom_pair_invariants",
    TopologicalTorsionFingerprint: "topological_torsion_invariants",
    RDKitFingerprint: "rdkit_invariants",
}

# Component names are written out here, rather than imported, so that tests do not
# take expectations from the code under test.

# components of "atom_pair_invariants" preset, i.e. atom pair components without
# chirality
ATOM_PAIR_PRESET_COMPONENTS = ["neighbor_count", "pi_electrons", "atom_type"]

PHARMACOPHORIC_COMPONENTS = [
    "donor",
    "acceptor",
    "aromatic",
    "halogen",
    "basic",
    "acidic",
]

ECFP_COMPONENTS = [
    "atomic_number",
    "total_degree",
    "total_hydrogens",
    "formal_charge",
    "mass_difference",
    "ring_membership",
]

# all 16 atom invariant components, i.e. without topological torsion correction
ALL_16_ATOM_INVARIANT_COMPONENTS = [
    *ATOM_PAIR_PRESET_COMPONENTS,
    "chirality",
    *PHARMACOPHORIC_COMPONENTS,
    *ECFP_COMPONENTS,
]

# components of each preset
ATOM_INVARIANT_PRESET_COMPONENTS = {
    "ecfp_invariants": set(ECFP_COMPONENTS),
    "atom_pair_invariants": set(ATOM_PAIR_PRESET_COMPONENTS),
    "topological_torsion_invariants": {
        *ATOM_PAIR_PRESET_COMPONENTS,
        "topological_torsion_correction",
    },
    "pharmacophoric_invariants": set(PHARMACOPHORIC_COMPONENTS),
}

UINT32_MAX = 0xFFFFFFFF

DRUG_LIKE_SMILES = [
    "CCO",
    "CC(=O)Oc1ccccc1C(=O)O",
    "CN1C=NC2=C1C(=O)N(C)C(=O)N2C",
    "CC(C)CC(N)C(=O)O",
    "FC(F)(F)c1ccc(N)cc1",
    "O=S(=O)(N)c1ccccc1",
    "[O-][N+](=O)c1ccccc1",
    "C[C@H](N)C(=O)O",
    "C[C@@H](N)C(=O)O",
    "c1ccc2[nH]ccc2c1",
    "C1CC1Cl",
    "CC#N",
    "C=C=C",
]

EDGE_CASE_SMILES = [
    "*",  # bare dummy atom
    "*CC",  # dummy atom, degree 1
    "*c1ccccc1",  # dummy atom on an aromatic ring
    "B",  # isolated boron, atom code 0, wraps around in torsion correction
    "[BH4-]",
    "[B-](F)(F)(F)F",
    "OB(O)c1ccccc1",
    "C",  # single heavy atom
    "[Na+].[Cl-]",  # disconnected single atoms
    "[Fe+2]",  # metal outside the atom type table
    "[Bi]",  # last element of RDKit atom type table
    "[H][H]",
    "[2H]C([2H])([2H])O",  # isotopes, for mass_difference
    "[13CH4]",
    "C[N+](C)(C)C",  # formal charges
    "c1cc[nH]c1",
    "N#N",
    "C[Zr](C)(C)(C)(C)(C)(C)C",  # degree 8, wraps around neighbor count field
    "C[Zr](C)(C)(C)(C)(C)C",  # degree 7
    "F[C@H](Cl)Br",  # stereocenters for chirality
    "C[C@H]1CC[C@@H](C)CC1",  # stereo without CIP labels
]

ALL_TEST_SMILES = DRUG_LIKE_SMILES + EDGE_CASE_SMILES


def parse_smiles(smiles: str) -> Mol:
    mol = MolFromSmiles(smiles)
    assert mol is not None, f"test molecule {smiles} does not parse"
    return mol


def compute_atom_invariants(components, smiles: str) -> list[int]:
    return create_atom_invariants_function(components)(parse_smiles(smiles))


def compute_count_fingerprints(fp_cls, smiles_list, **params):
    return fp_cls(count=True, **params).transform(smiles_list)


def include_flags_selecting(fp_cls, components) -> dict[str, bool | None]:
    # include_* parameters selecting exactly given components, with atom_invariants
    # set to None, since RDKit fingerprint uses a preset by default
    flags: dict[str, bool | None] = {
        f"include_{c}": c in components for c in fp_cls._atom_invariant_flags
    }
    return {"atom_invariants": None, **flags}


def rdkit_morgan_atom_invariants(mol: Mol, include_ring_membership: bool) -> Counter:
    # Morgan features of radius 0 are atom invariants themselves, so this gives
    # invariants computed by RDKit MorganAtomInvGenerator, as a multiset, since
    # atom order is lost
    generator = GetMorganGenerator(
        radius=0,
        atomInvariantsGenerator=GetMorganAtomInvGen(
            includeRingMembership=include_ring_membership
        ),
    )
    return Counter(generator.GetSparseCountFingerprint(mol).GetNonzeroElements())
