"""
Tests of configurable atom invariants, shared by ECFP, Atom Pair, Topological Torsion
and RDKit fingerprints.

Invariant components reimplement RDKit C++ code in Python, so they are compared with
RDKit directly, both per atom and as whole fingerprints, on molecules including edge
cases (dummy atoms, boron, metals, isotopes, high degree atoms, stereocenters).
Component names and expected bit layouts are written out here, rather than imported,
so that tests do not take expectations from the code under test.
"""
