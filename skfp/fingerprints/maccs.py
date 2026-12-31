# copyright notice for MACCS, which is based on RDKit:
#
#  Copyright (C) 2002-2012 Greg Landrum and Rational Discovery LLC
#   This file is part of the RDKit.
#   The contents are covered by the terms of the BSD license
#   which is included in the file license.txt, found at the root
#   of the RDKit source tree.
#
# we include copy of that license in skfp/fingerprints/data/RDKit_license.txt
# source: https://github.com/rdkit/rdkit/blob/master/rdkit/Chem/MACCSkeys.py

from collections.abc import Sequence

import numpy as np
from rdkit.Chem import GetMolFrags, Mol, MolFromSmarts
from scipy.sparse import csr_array

from skfp.bases import BaseFingerprintTransformer
from skfp.utils import ensure_mols

# (name, SMARTS) of counted substructures, None if computed without SMARTS
# ring patterns use @ (ring bond) instead of ~ (any bond), which is equivalent but faster
COUNT_FEATURES: list[tuple[str, str | None]] = [
    ("fragments", None),
    ("N", "[#7]"),
    ("O", "[#8]"),
    ("F", "[#9]"),
    ("Si", "[#14]"),
    ("P", "[#15]"),
    ("S", "[#16]"),
    ("Cl", "[#17]"),
    ("Br", "[#35]"),
    ("I", "[#53]"),
    ("Aromatic", "a"),
    ("X (HALOGEN)", "[F,Cl,Br,I]"),
    ("CHARGE", "[!+0]"),
    ("QH", "[!#6;!#1;!H0]"),
    ("OTHER", "[!#1;!#6;!#7;!#8;!#9;!#14;!#15;!#16;!#17;!#35;!#53]"),
    ("Group IA (Alkali Metal)", "[Li,Na,K,Rb,Cs,Fr]"),
    ("Group IB,IIB (Cu..)", "[Cu,Zn,Ag,Cd,Au,Hg]"),
    ("Group IIa (Alkaline earth)", "[Be,Mg,Ca,Sr,Ba,Ra]"),
    ("Group IIIA (B...)", "[#5,#13,#31,#49,#81]"),
    ("Group IIIB,IVB (Sc...)", "[Sc,Ti,Y,Zr,Hf]"),
    ("Group IVa,Va,VIa Rows 4-6", "[#32,#33,#34,#50,#51,#52,#82,#83,#84]"),
    ("Group VB,VIB,VIIB", "[V,Cr,Mn,Nb,Mo,Tc,Ta,W,Re]"),
    ("Group VIII (Fe...)", "[Fe,Co,Ni,Ru,Rh,Pd,Os,Ir,Pt]"),
    ("actinide", "[Ac,Th,Pa,U,Np,Pu,Am,Cm,Bk,Cf,Es,Fm,Md,No,Lr]"),
    ("Lanthanide", "[La,Ce,Pr,Nd,Pm,Sm,Eu,Gd,Tb,Dy,Ho,Er,Tm,Yb,Lu]"),
    ("Ring", "[R]"),
    ("Aromatic Ring", None),
    ("Heterocyclic atom", "[!#6;R]"),
    ("S Heterocycle", "[#16R]"),
    ("O Heterocycle", "[#8R]"),
    ("N Heterocycle", "[#7;R]"),
    ("3-membered ring", "*@1@*@*@1"),
    ("4-membered ring", "*@1@*@*@*@1"),
    ("5-membered ring", "*@1@*@*@*@*@1"),
    ("6-membered ring", "*@1@*@*@*@*@*@1"),
    ("7-membered ring", "*@1@*@*@*@*@*@*@1"),
    ("8-membered ring or larger", None),
    ("S-S", "[#16]-[#16]"),
    ("N-O", "[#7]-[#8]"),
    ("NS", "[#7]~[#16]"),
    ("S-O", "[#16]-[#8]"),
    ("NN", "[#7]~[#7]"),
    ("S=O", "[#16]=[#8]"),
    ("N=O", "[#7]=[#8]"),
    ("C%N", "c:n"),
    ("QS", "[!#6;!#1]~[#16]"),
    ("NO", "[#7]~[#8]"),
    ("S=A", "[#16]=*"),
    ("C=N", "[#6]=[#7]"),
    ("NH2", "[NH2]"),
    ("QN", "[!#6;!#1]~[#7]"),
    ("C=C", "[#6]=[#6]"),
    ("QO", "[!#6;!#1]~[#8]"),
    ("QX", "[!#6;!#1]~[F,Cl,Br,I]"),
    ("N=A", "[#7]=*"),
    ("QQ", "[!#6;!#1]~[!#6;!#1]"),
    ("O=A", "[#8]=*"),
    ("OH", "[O;!H0]"),
    ("CH3", "[CH3]"),
    ("C;H3,H4", "[C;H3,H4]"),
    ("NH", "[#7;!H0]"),
    ("C=O", "[#6]=[#8]"),
    ("C-O", "[#6]-[#8]"),
    ("C-N", "[#6]-[#7]"),
    ("CTC", "[#6]#[#6]"),
    ("CTN", "[#6]#[#7]"),
    ("CSO", "[#6]~[#16]~[#8]"),
    ("CSN", "[#6]~[#16]~[#7]"),
    ("CH2=A", "[CH2]=*"),
    ("C=CN", "[#6]=[#6]~[#7]"),
    ("SAN", "[#16]~*~[#7]"),
    ("OSO", "[#8]~[#16]~[#8]"),
    ("QSQ", "[!#6;!#1]~[#16]~[!#6;!#1]"),
    ("Snot%A%A", "[#16]!:*:*"),
    ("QQH", "[!#6;!#1]~[!#6;!#1;!H0]"),
    ("QNQ", "[!#6;!#1]~[#7]~[!#6;!#1]"),
    ("NAN", "[#7]~*~[#7]"),
    ("NCO", "[#7]~[#6]~[#8]"),
    ("NAO", "[#7]~*~[#8]"),
    ("OCO", "[#8]~[#6]~[#8]"),
    ("A!O!A", "*!@[#8]!@*"),
    ("A$!A$A", "*@*!@*@*"),
    ("A$A!S", "*@*!@[#16]"),
    ("X!A$A", "[F,Cl,Br,I]!@*@*"),
    ("A$A!O", "*@*!@[#8]"),
    ("A$A!N", "*@*!@[#7]"),
    ("Nnot%A%A", "[#7]!:*:*"),
    ("NC(O)N", "[#7]~[#6](~[#8])~[#7]"),
    ("NC(C)N", "[#7]~[#6](~[#6])~[#7]"),
    ("QAAA@1", "[!#6;!#1]@1@*@*@*@1"),
    ("ON(C)C", "[#8]~[#7](~[#6])~[#6]"),
    ("OC(O)O", "[#8]~[#6](~[#8])~[#8]"),
    ("QAA@1", "[!#6;!#1]@1@*@*@1"),
    ("C=C(Q)Q", "[#6]=[#6](~[!#6;!#1])~[!#6;!#1]"),
    ("NC(O)O", "[#7]~[#6](~[#8])~[#8]"),
    ("NC(N)N", "[#7]~[#6](~[#7])~[#7]"),
    ("C$=C($A)$A", "[#6]=;@[#6](@*)@*"),
    ("QCH2Q", "[!#6;!#1]~[CH2]~[!#6;!#1]"),
    ("CQ(C)(C)A", "[#6]~[!#6;!#1](~[#6])(~[#6])~*"),
    ("OS(O)O", "[#8]~[#16](~[#8])~[#8]"),
    ("QHAQH", "[!#6;!#1;!H0]~*~[!#6;!#1;!H0]"),
    ("OQ(O)O", "[#8]~[!#6;!#1](~[#8])(~[#8])"),
    ("C=C(C)C", "[#6]=[#6](~[#6])~[#6]"),
    ("QHAAAQH", "[!#6;!#1;!H0]~*~*~*~[!#6;!#1;!H0]"),
    ("QHAAQH", "[!#6;!#1;!H0]~*~*~[!#6;!#1;!H0]"),
    ("ON(O)C", "[#8]~[#7](~[#8])~[#6]"),
    ("AS(A)A", "*~[#16](~*)~*"),
    ("CC(C)(C)A", "[#6]~[#6](~[#6])(~[#6])~*"),
    ("QHQH", "[!#6;!#1;!H0]~[!#6;!#1;!H0]"),
    ("OAAO", "[#8]~*~*~[#8]"),
    ("CH3ACH3", "[CH3]~*~[CH3]"),
    ("A!N$A", "*!@[#7]@*"),
    ("C=C(A)A", "[#6]=[#6](~*)~*"),
    ("NAAN", "[#7]~*~*~[#7]"),
    ("NAAAN", "[#7]~*~*~*~[#7]"),
    ("SA(A)A", "[#16]~*(~*)~*"),
    ("ACH2QH", "*~[CH2]~[!#6;!#1;!H0]"),
    ("QAAAA@1", "[!#6;!#1]@1@*@*@*@*@1"),
    ("CN(C)C", "[#6]~[#7](~[#6])~[#6]"),
    ("CH2QCH2", "[C;H2,H3][!#6;!#1][C;H2,H3]"),
    ("OAAAO", "[#8]~*~*~*~[#8]"),
    (
        "QHAACH2A",
        "[$([!#6;!#1;!H0]~*~*~[CH2]~*),$([!#6;!#1;!H0;R]1@[R]@[R]@[CH2;R]1),$([!#6;!#1;!H0]~[R]1@[R]@[CH2;R]1)]",
    ),
    (
        "QHAAACH2A",
        "[$([!#6;!#1;!H0]~*~*~*~[CH2]~*),$([!#6;!#1;!H0;R]1@[R]@[R]@[R]@[CH2;R]1),$([!#6;!#1;!H0]~[R]1@[R]@[R]@[CH2;R]1),$([!#6;!#1;!H0]~*~[R]1@[R]@[CH2;R]1)]",
    ),
    ("OC(N)C", "[#8]~[#6](~[#7])~[#6]"),
    ("QCH3", "[!#6;!#1]~[CH3]"),
    ("NAAO", "[#7]~*~*~[#8]"),
    ("NAAAO", "[#7]~*~*~*~[#8]"),
    ("QAAAAA@1", "[!#6;!#1]@1@*@*@*@*@*@1"),
    ("ACH2N", "*~[CH2]~[#7]"),
    ("QHACH2A", "[!#6;!#1;!H0]~*~[CH2]~*"),
    ("A$A($A)$A", "*@*(@*)@*"),
    ("QA(Q)Q", "[!#6;!#1]~*(~[!#6;!#1])~[!#6;!#1]"),
    ("XA(A)A", "[F,Cl,Br,I]~*(~*)~*"),
    ("CH3AAACH2A", "[CH3]~*~*~*~[CH2]~*"),
    ("ACH2O", "*~[CH2]~[#8]"),
    ("NACH2A", "[#7]~*~[CH2]~*"),
    ("AA(A)(A)A", "*~*(~*)(~*)~*"),
    ("Onot%A%A", "[#8]!:*:*"),
    ("CH3CH2A", "[CH3]~[CH2]~*"),
    ("CH3ACH2A", "[CH3]~*~[CH2]~*"),
    ("CH3AACH2A", "[$([CH3]~*~*~[CH2]~*),$([CH3]~*1~*~[CH2]1)]"),
    ("ACH2CH2A", "[$(*~[CH2]~[CH2]~*),$(*1~[CH2]~[CH2]1)]"),
    ("AN(A)A", "*~[#7](~*)~*"),
    (
        "ACH2AAACH2A",
        "[$(*~[CH2]~*~*~*~[CH2]~*),$([R]1@[CH2;R]@[R]@[R]@[R]@[CH2;R]1),$(*~[CH2]~[R]1@[R]@[R]@[CH2;R]1),$(*~[CH2]~*~[R]1@[R]@[CH2;R]1)]",
    ),
    (
        "ACH2AACH2A",
        "[$(*~[CH2]~*~*~[CH2]~*),$([R]1@[CH2]@[R]@[R]@[CH2;R]1),$(*~[CH2]~[R]1@[R]@[CH2;R]1)]",
    ),
    ("OACH2A", "[#8]~*~[CH2]~*"),
    ("QCH2A", "[!#6;!#1]~[CH2]~*"),
    ("Anot%A%Anot%A", "*!:*:*!:*"),
    ("AQ(A)A", "*~[!#6;!#1](~*)~*"),
    ("A!A$A!A", "*!@*@*!@*"),
    ("OC(C)C", "[#8]~[#6](~[#6])~[#6]"),
    ("A!CH2!A", "*!@[CH2]!@*"),
    ("NA(A)A", "[#7]~*(~*)~*"),
]

# features necessary only for MACCS keys, i.e. the binary variant
BINARY_ONLY_FEATURES: list[tuple[str, str | None]] = [
    ("ISOTOPE", None),
    ("atomic num >103", "[#104]"),
    ("8M Ring or larger", None),
]

# (key name, counted feature name, minimal count to set the bit), in MACCS keys order
MACCS_KEYS: list[tuple[str, str, int]] = [
    ("ISOTOPE", "ISOTOPE", 1),
    ("atomic num >103", "atomic num >103", 1),
    ("Group IVa,Va,VIa Rows 4-6 ", "Group IVa,Va,VIa Rows 4-6", 1),
    ("actinide", "actinide", 1),
    ("Group IIIB,IVB", "Group IIIB,IVB (Sc...)", 1),
    ("Lanthanide", "Lanthanide", 1),
    ("Group VB,VIB,VIIB", "Group VB,VIB,VIIB", 1),
    ("QAAA@1", "QAAA@1", 1),
    ("Group VIII (Fe...)", "Group VIII (Fe...)", 1),
    ("Group IIa (Alkaline earth)", "Group IIa (Alkaline earth)", 1),
    ("4M Ring", "4-membered ring", 1),
    ("Group IB,IIB (Cu..)", "Group IB,IIB (Cu..)", 1),
    ("ON(C)C", "ON(C)C", 1),
    ("S-S", "S-S", 1),
    ("OC(O)O", "OC(O)O", 1),
    ("QAA@1", "QAA@1", 1),
    ("CTC", "CTC", 1),
    ("Group IIIA (B...) ", "Group IIIA (B...)", 1),
    ("7M Ring", "7-membered ring", 1),
    ("Si", "Si", 1),
    ("C=C(Q)Q", "C=C(Q)Q", 1),
    ("3M Ring", "3-membered ring", 1),
    ("NC(O)O", "NC(O)O", 1),
    ("N-O", "N-O", 1),
    ("NC(N)N", "NC(N)N", 1),
    ("C$=C($A)$A", "C$=C($A)$A", 1),
    ("I", "I", 1),
    ("QCH2Q", "QCH2Q", 1),
    ("P", "P", 1),
    ("CQ(C)(C)A", "CQ(C)(C)A", 1),
    ("QX", "QX", 1),
    ("CSN", "CSN", 1),
    ("NS", "NS", 1),
    ("CH2=A", "CH2=A", 1),
    ("Group IA (Alkali Metal)", "Group IA (Alkali Metal)", 1),
    ("S Heterocycle", "S Heterocycle", 1),
    ("NC(O)N", "NC(O)N", 1),
    ("NC(C)N", "NC(C)N", 1),
    ("OS(O)O", "OS(O)O", 1),
    ("S-O", "S-O", 1),
    ("CTN", "CTN", 1),
    ("F", "F", 1),
    ("QHAQH", "QHAQH", 1),
    ("OTHER", "OTHER", 1),
    ("C=CN", "C=CN", 1),
    ("BR", "Br", 1),
    ("SAN", "SAN", 1),
    ("OQ(O)O", "OQ(O)O", 1),
    ("CHARGE  ", "CHARGE", 1),
    ("C=C(C)C", "C=C(C)C", 1),
    ("CSO", "CSO", 1),
    ("NN", "NN", 1),
    ("QHAAAQH", "QHAAAQH", 1),
    ("QHAAQH", "QHAAQH", 1),
    ("OSO", "OSO", 1),
    ("ON(O)C", "ON(O)C", 1),
    ("O Heterocycle", "O Heterocycle", 1),
    ("QSQ", "QSQ", 1),
    ("Snot%A%A", "Snot%A%A", 1),
    ("S=O", "S=O", 1),
    ("AS(A)A", "AS(A)A", 1),
    ("A$!A$A", "A$!A$A", 1),
    ("N=O", "N=O", 1),
    ("A$A!S", "A$A!S", 1),
    ("C%N", "C%N", 1),
    ("CC(C)(C)A", "CC(C)(C)A", 1),
    ("QS", "QS", 1),
    ("QHQH", "QHQH", 1),
    ("QQH", "QQH", 1),
    ("QNQ", "QNQ", 1),
    ("NO", "NO", 1),
    ("OAAO", "OAAO", 1),
    ("S=A", "S=A", 1),
    ("CH3ACH3", "CH3ACH3", 1),
    ("A!N$A", "A!N$A", 1),
    ("C=C(A)A", "C=C(A)A", 1),
    ("NAN", "NAN", 1),
    ("C=N", "C=N", 1),
    ("NAAN", "NAAN", 1),
    ("NAAAN", "NAAAN", 1),
    ("SA(A)A", "SA(A)A", 1),
    ("ACH2QH", "ACH2QH", 1),
    ("QAAAA@1", "QAAAA@1", 1),
    ("NH2", "NH2", 1),
    ("CN(C)C", "CN(C)C", 1),
    ("CH2QCH2", "CH2QCH2", 1),
    ("X!A$A", "X!A$A", 1),
    ("S", "S", 1),
    ("OAAAO", "OAAAO", 1),
    ("QHAACH2A", "QHAACH2A", 1),
    ("QHAAACH2A", "QHAAACH2A", 1),
    ("OC(N)C", "OC(N)C", 1),
    ("QCH3", "QCH3", 1),
    ("QN", "QN", 1),
    ("NAAO", "NAAO", 1),
    ("5 M ring", "5-membered ring", 1),
    ("NAAAO", "NAAAO", 1),
    ("QAAAAA@1", "QAAAAA@1", 1),
    ("C=C", "C=C", 1),
    ("ACH2N", "ACH2N", 1),
    ("8M Ring or larger", "8M Ring or larger", 1),
    ("QO", "QO", 1),
    ("CL", "Cl", 1),
    ("QHACH2A", "QHACH2A", 1),
    ("A$A($A)$A", "A$A($A)$A", 1),
    ("QA(Q)Q", "QA(Q)Q", 1),
    ("XA(A)A", "XA(A)A", 1),
    ("CH3AAACH2A", "CH3AAACH2A", 1),
    ("ACH2O", "ACH2O", 1),
    ("NCO", "NCO", 1),
    ("NACH2A", "NACH2A", 1),
    ("AA(A)(A)A", "AA(A)(A)A", 1),
    ("Onot%A%A", "Onot%A%A", 1),
    ("CH3CH2A", "CH3CH2A", 1),
    ("CH3ACH2A", "CH3ACH2A", 1),
    ("CH3AACH2A", "CH3AACH2A", 1),
    ("NAO", "NAO", 1),
    ("ACH2CH2A > 1", "ACH2CH2A", 2),
    ("N=A", "N=A", 1),
    ("Heterocyclic atom > 1", "Heterocyclic atom", 2),
    ("N Heterocycle", "N Heterocycle", 1),
    ("AN(A)A", "AN(A)A", 1),
    ("OCO", "OCO", 1),
    ("QQ", "QQ", 1),
    ("Aromatic Ring > 1", "Aromatic Ring", 2),
    ("A!O!A", "A!O!A", 1),
    ("A$A!O > 1", "A$A!O", 2),
    ("ACH2AAACH2A", "ACH2AAACH2A", 1),
    ("ACH2AACH2A", "ACH2AACH2A", 1),
    ("QQ > 1", "QQ", 2),
    ("QH > 1", "QH", 2),
    ("OACH2A", "OACH2A", 1),
    ("A$A!N", "A$A!N", 1),
    ("X (HALOGEN)", "X (HALOGEN)", 1),
    ("Nnot%A%A", "Nnot%A%A", 1),
    ("O=A>1 ", "O=A", 2),
    ("Heterocycle", "Heterocyclic atom", 1),
    ("QCH2A>1", "QCH2A", 2),
    ("OH", "OH", 1),
    ("O > 3", "O", 4),
    ("CH3 > 2", "CH3", 3),
    ("N > 1", "N", 2),
    ("A$A!O", "A$A!O", 1),
    ("Anot%A%Anot%A", "Anot%A%Anot%A", 1),
    ("6M ring > 1", "6-membered ring", 2),
    ("O > 2", "O", 3),
    ("ACH2CH2A", "ACH2CH2A", 1),
    ("AQ(A)A", "AQ(A)A", 1),
    ("CH3 > 1", "C;H3,H4", 2),
    ("A!A$A!A", "A!A$A!A", 1),
    ("NH", "NH", 1),
    ("OC(C)C", "OC(C)C", 1),
    ("QCH2A", "QCH2A", 1),
    ("C=O", "C=O", 1),
    ("A!CH2!A", "A!CH2!A", 1),
    ("NA(A)A", "NA(A)A", 1),
    ("C-O", "C-O", 1),
    ("C-N", "C-N", 1),
    ("O>1", "O", 2),
    ("CH3", "C;H3,H4", 1),
    ("N", "N", 1),
    ("Aromatic", "Aromatic", 1),
    ("6M Ring", "6-membered ring", 1),
    ("O", "O", 1),
    ("Ring", "Ring", 1),
    ("Fragments", "fragments", 2),
]

# rings of size 8-14, including those consisting of smaller fused rings
LARGE_RINGS_SMARTS = [f"*@1{'@*' * (size - 2)}@*1" for size in range(8, 15)]


class MACCSFingerprint(BaseFingerprintTransformer):
    """
    MACCS fingerprint.

    This is a substructure fingerprint, based on publicly available MDL definitions, and
    refined by Gregory Landrum for RDKit [1]_. Binary variant gives the same results as
    RDKit, but is computed independently, by thresholding substructure counts.
    Note that full public definitions are not available, and packages differ [2]_.

    The only difference from RDKit is the number of features. RDKit adds an artificial
    0th feature with all zeros, to simulate 1-based indexing [3]_. We use exactly 166
    features, removing said constant feature. First feature is also always zero, since
    it means "ISOTOPE", not supported by RDKit. Consider removing them before to further
    processing, e.g. using ``VarianceThreshold``.

    Count variant is an original one. It counts substructures instead of only checking
    for their existence. It also has fewer features, because RDKit MACCS has separate
    features checking e.g. the number of oxygens. The ordering of features also differs,
    and there are no constant zero features.

    Parameters
    ----------
    count : bool, default=False
        Whether to return binary (bit) features, or the count-based variant.

    sparse : bool, default=False
        Whether to return dense NumPy array, or sparse SciPy CSR array.

    n_jobs : int, default=None
        The number of jobs to run in parallel. :meth:`transform` is parallelized
        over the input molecules. ``None`` means 1 unless in a
        :obj:`joblib.parallel_backend` context. ``-1`` means using all processors.
        See scikit-learn documentation on ``n_jobs`` for more details.

    batch_size : int, default=None
        Number of inputs processed in each batch. ``None`` divides input data into
        equal-sized parts, as many as ``n_jobs``.

    verbose : int or dict, default=0
        Controls the verbosity when computing fingerprints.
        If a dictionary is passed, it is treated as kwargs for ``tqdm()``,
        and can be used to control the progress bar.

    Attributes
    ----------
    n_features_out : int = 166 or 153.
        Number of output features, size of fingerprints. Equal to 166 for the bit
        variant, and 153 for count.

    requires_conformers : bool = False
        This fingerprint uses only 2D molecular graphs and does not require conformers.

    References
    ----------
    .. [1] RDKit MACCS implementation
        https://github.com/rdkit/rdkit/blob/3457c1eb60846ea821e4a319f3505933027d3cf8/rdkit/Chem/MACCSkeys.py

    .. [2] `Andrew Dalke
        "MACCS key 44"
        <http://www.dalkescientific.com/writings/diary/archive/2014/10/17/maccs_key_44.html>`_

    .. [3] RDKit MACCS 167 features discussion
        https://github.com/rdkit/rdkit/issues/1726

    Examples
    --------
    >>> from skfp.fingerprints import MACCSFingerprint
    >>> smiles = ["O", "CC", "[C-]#N", "CC=O"]
    >>> fp = MACCSFingerprint()
    >>> fp
    MACCSFingerprint()

    >>> fp.transform(smiles)
    array([[0, 0, 0, ..., 1, 0, 0],
           [0, 0, 0, ..., 0, 0, 0],
           [0, 0, 0, ..., 0, 0, 0],
           [0, 0, 0, ..., 1, 0, 0]], dtype=uint8)
    """

    def __init__(
        self,
        count: bool = False,
        sparse: bool = False,
        n_jobs: int | None = None,
        batch_size: int | None = None,
        verbose: int | dict = 0,
    ):
        super().__init__(
            count=count,
            sparse=sparse,
            n_jobs=n_jobs,
            batch_size=batch_size,
            verbose=verbose,
        )

        # SMARTS patterns are compiled only once, here; this is done for both variants,
        # since "count" parameter can be changed later with set_params()
        features = COUNT_FEATURES + BINARY_ONLY_FEATURES
        self._patterns = [
            (name, MolFromSmarts(smarts) if smarts else None)
            for name, smarts in features
        ]
        self._large_rings = [MolFromSmarts(smarts) for smarts in LARGE_RINGS_SMARTS]

        # binary variant: each MACCS key checks if a feature occurs at least a given
        # number of times, e.g. key "O > 2" is set if feature "O" has count at least 3
        feature_idxs = {name: idx for idx, (name, _) in enumerate(features)}
        self._key_feature_idxs = [feature_idxs[feature] for _, feature, _ in MACCS_KEYS]
        self._key_min_counts = [min_count for _, _, min_count in MACCS_KEYS]

        # binary variant: we can stop searching for a feature after this many matches,
        # i.e. the largest count checked by any key, e.g. 4 for "O" (key "O > 3")
        self._max_needed_counts = [1 for _ in features]
        for idx, min_count in zip(
            self._key_feature_idxs, self._key_min_counts, strict=True
        ):
            self._max_needed_counts[idx] = max(self._max_needed_counts[idx], min_count)

    @property
    def n_features_out(self) -> int:
        """
        Number of output features: 166 for binary variant, 157 for count.
        """
        return len(COUNT_FEATURES) if self.count else len(MACCS_KEYS)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:  # noqa: ARG002
        """
        Get fingerprint output feature names. They correspond to substructure
        names defined by Greg Landrum, based on publicly available MACCS Keys
        definitions.

        Parameters
        ----------
        input_features : array-like of str or None, default=None
            Unused, kept for scikit-learn compatibility.

        Returns
        -------
        feature_names_out : ndarray of str objects
            MACCS feature names.
        """
        features = COUNT_FEATURES if self.count else MACCS_KEYS
        return np.asarray([feature[0] for feature in features], dtype=object)

    def transform(
        self, X: Sequence[str | Mol], copy: bool = False
    ) -> np.ndarray | csr_array:
        """
        Compute MACCS fingerprints. Output shape depends on ``count``
        parameter.

        Parameters
        ----------
        X : {sequence, array-like} of shape (n_samples,)
            Sequence containing SMILES strings or RDKit ``Mol`` objects.

        copy : bool, default=False
            Copy the input X or not.

        Returns
        -------
        X : {ndarray, sparse matrix} of shape (n_samples, self.n_features_out)
            Array with fingerprints.
        """
        return super().transform(X, copy)

    def _calculate_fingerprint(self, X: Sequence[str | Mol]) -> np.ndarray | csr_array:
        X = ensure_mols(X)

        if self.count:
            X = np.array([self._get_counts(mol) for mol in X], dtype=np.uint32)
        else:
            X = np.array([self._get_capped_counts(mol) for mol in X])
            X = X[:, self._key_feature_idxs] >= self._key_min_counts
            X = X.astype(np.uint8)

        return csr_array(X) if self.sparse else X

    def _get_counts(self, mol: Mol) -> list[int]:
        non_smarts_counts = self._get_non_smarts_counts(mol)
        return [
            len(mol.GetSubstructMatches(pattern))
            if pattern is not None
            else non_smarts_counts[name]
            for name, pattern in self._patterns[: len(COUNT_FEATURES)]
        ]

    def _get_capped_counts(self, mol: Mol) -> list[int]:
        # counts for the binary variant, which stop at the largest count checked by
        # any MACCS key, typically 1; this is faster than finding all matches
        non_smarts_counts = self._get_non_smarts_counts(mol)
        return [
            len(mol.GetSubstructMatches(pattern, maxMatches=max_count))
            if pattern is not None
            else non_smarts_counts[name]
            for (name, pattern), max_count in zip(
                self._patterns, self._max_needed_counts, strict=True
            )
        ]

    def _get_non_smarts_counts(self, mol: Mol) -> dict[str, int]:
        rings = mol.GetRingInfo().BondRings()
        counts = {
            "fragments": len(GetMolFrags(mol)),
            "Aromatic Ring": sum(
                all(mol.GetBondWithIdx(bond_idx).GetIsAromatic() for bond_idx in ring)
                for ring in rings
            ),
            "8-membered ring or larger": sum(len(ring) >= 8 for ring in rings),
        }
        if not self.count:
            counts["ISOTOPE"] = 0  # not supported, same as in RDKit
            counts["8M Ring or larger"] = any(
                mol.HasSubstructMatch(pattern) for pattern in self._large_rings
            )
        return counts
