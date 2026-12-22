import os

import numpy as np
import pandas as pd
from sklearn.utils._param_validation import validate_params

from skfp.datasets.utils import fetch_dataset, get_mol_strings_and_labels


@validate_params(
    {
        "data_dir": [None, str, os.PathLike],
        "as_frame": ["boolean"],
        "verbose": ["boolean"],
        "force_update": ["boolean"],
    },
    prefer_skip_nested_validation=True,
)
def load_hlm_clint(
    data_dir: str | os.PathLike | None = None,
    as_frame: bool = False,
    verbose: bool = False,
    force_update: bool = False,
) -> pd.DataFrame | tuple[list[str], np.ndarray]:
    r"""
    Load the HLM CLint dataset from the Biogen ADME benchmark.

    The task is to predict the log10 of human liver microsomal intrinsic
    clearance (HLM CLint, in mL/min/kg) of molecules [1]_.

    ==================   =================
    Tasks                                1
    Task type                   regression
    Total samples                     3086
    Recommended split    predefined random
    Recommended metric                 MAE
    ==================   =================

    Parameters
    ----------
    data_dir : {None, str, path-like}, default=None
        Path to the root data directory. If ``None``, currently set scikit-learn directory
        is used, by default `$HOME/scikit_learn_data`.

    as_frame : bool, default=False
        If True, returns the raw DataFrame with columns: "SMILES", "label". Otherwise,
        returns SMILES as list of strings, and labels as a NumPy array (1D float vector).

    verbose : bool, default=False
        If True, progress bar will be shown for downloading or loading files.

    force_update : bool, default=False
        If True, always re-download the dataset from HuggingFace Hub, even if
        it is already present locally. If False, the dataset is downloaded only
        if it is not yet available locally.

    Returns
    -------
    data : pd.DataFrame or tuple(list[str], np.ndarray)
        Depending on the ``as_frame`` argument, one of:
        - Pandas DataFrame with columns: "SMILES", "label"
        - tuple of: list of strings (SMILES), NumPy array (labels)

    References
    ----------
    .. [1] `Fang, Cheng, et al.
        "Prospective Validation of Machine Learning Algorithms for Absorption,
        Distribution, Metabolism, and Excretion Prediction: An Industrial Perspective"
        J. Chem. Inf. Model. 2023, 63, 11, 3263-3274
        <https://doi.org/10.1021/acs.jcim.3c00160>`_

    Examples
    --------
    >>> from skfp.datasets.biogen_adme import load_hlm_clint
    >>> dataset = load_hlm_clint()
    >>> dataset  # doctest: +SKIP
    (['COCCN(C)c1ccc(CN2CCc3nn(C)c(=O)cc3C2)cn1', ..., 'Cc1ccc2cc(C(=O)N(C)CCC#N)[nH]c2c1'], \
    array([0.676, ..., 1.791]))
    """
    df = fetch_dataset(
        data_dir,
        dataset_name="Biogen_ADME_HLM_CLint_v2",
        filename="hlm_clint.csv",
        verbose=verbose,
        force_update=force_update,
    )
    return df if as_frame else get_mol_strings_and_labels(df)


@validate_params(
    {
        "data_dir": [None, str, os.PathLike],
        "as_frame": ["boolean"],
        "verbose": ["boolean"],
        "force_update": ["boolean"],
    },
    prefer_skip_nested_validation=True,
)
def load_mdr1_mdck_er(
    data_dir: str | os.PathLike | None = None,
    as_frame: bool = False,
    verbose: bool = False,
    force_update: bool = False,
) -> pd.DataFrame | tuple[list[str], np.ndarray]:
    r"""
    Load the MDR1-MDCK ER dataset from the Biogen ADME benchmark.

    The task is to predict the log10 of MDR1-MDCK efflux ratio
    (B-A/A-B) of molecules [1]_.

    ==================   =================
    Tasks                                1
    Task type                   regression
    Total samples                     2641
    Recommended split    predefined random
    Recommended metric                 MAE
    ==================   =================

    Parameters
    ----------
    data_dir : {None, str, path-like}, default=None
        Path to the root data directory. If ``None``, currently set scikit-learn directory
        is used, by default `$HOME/scikit_learn_data`.

    as_frame : bool, default=False
        If True, returns the raw DataFrame with columns: "SMILES", "label". Otherwise,
        returns SMILES as list of strings, and labels as a NumPy array (1D float vector).

    verbose : bool, default=False
        If True, progress bar will be shown for downloading or loading files.

    force_update : bool, default=False
        If True, always re-download the dataset from HuggingFace Hub, even if
        it is already present locally. If False, the dataset is downloaded only
        if it is not yet available locally.

    Returns
    -------
    data : pd.DataFrame or tuple(list[str], np.ndarray)
        Depending on the ``as_frame`` argument, one of:
        - Pandas DataFrame with columns: "SMILES", "label"
        - tuple of: list of strings (SMILES), NumPy array (labels)

    References
    ----------
    .. [1] `Fang, Cheng, et al.
        "Prospective Validation of Machine Learning Algorithms for Absorption,
        Distribution, Metabolism, and Excretion Prediction: An Industrial Perspective"
        J. Chem. Inf. Model. 2023, 63, 11, 3263-3274
        <https://doi.org/10.1021/acs.jcim.3c00160>`_

    Examples
    --------
    >>> from skfp.datasets.biogen_adme import load_mdr1_mdck_er
    >>> dataset = load_mdr1_mdck_er()
    >>> dataset  # doctest: +SKIP
    (['COCCCNc1nnc(-c2ccncc2)s1', ..., 'CCc1cnc(C)nc1-c1ccc(-c2cc[nH]n2)cc1'], \
    array([-0.184, ..., -0.07]))
    """
    df = fetch_dataset(
        data_dir,
        dataset_name="Biogen_ADME_MDR1-MDCK_ER_v2",
        filename="mdr1_mdck_er.csv",
        verbose=verbose,
        force_update=force_update,
    )
    return df if as_frame else get_mol_strings_and_labels(df)


@validate_params(
    {
        "data_dir": [None, str, os.PathLike],
        "as_frame": ["boolean"],
        "verbose": ["boolean"],
        "force_update": ["boolean"],
    },
    prefer_skip_nested_validation=True,
)
def load_solubility(
    data_dir: str | os.PathLike | None = None,
    as_frame: bool = False,
    verbose: bool = False,
    force_update: bool = False,
) -> pd.DataFrame | tuple[list[str], np.ndarray]:
    r"""
    Load the Solubility dataset from the Biogen ADME benchmark.

    The task is to predict the log10 of aqueous solubility at pH 6.8
    (in ug/mL) of molecules [1]_.

    ==================   =================
    Tasks                                1
    Task type                   regression
    Total samples                     2172
    Recommended split    predefined random
    Recommended metric                 MAE
    ==================   =================

    Parameters
    ----------
    data_dir : {None, str, path-like}, default=None
        Path to the root data directory. If ``None``, currently set scikit-learn directory
        is used, by default `$HOME/scikit_learn_data`.

    as_frame : bool, default=False
        If True, returns the raw DataFrame with columns: "SMILES", "label". Otherwise,
        returns SMILES as list of strings, and labels as a NumPy array (1D float vector).

    verbose : bool, default=False
        If True, progress bar will be shown for downloading or loading files.

    force_update : bool, default=False
        If True, always re-download the dataset from HuggingFace Hub, even if
        it is already present locally. If False, the dataset is downloaded only
        if it is not yet available locally.

    Returns
    -------
    data : pd.DataFrame or tuple(list[str], np.ndarray)
        Depending on the ``as_frame`` argument, one of:
        - Pandas DataFrame with columns: "SMILES", "label"
        - tuple of: list of strings (SMILES), NumPy array (labels)

    References
    ----------
    .. [1] `Fang, Cheng, et al.
        "Prospective Validation of Machine Learning Algorithms for Absorption,
        Distribution, Metabolism, and Excretion Prediction: An Industrial Perspective"
        J. Chem. Inf. Model. 2023, 63, 11, 3263-3274
        <https://doi.org/10.1021/acs.jcim.3c00160>`_

    Examples
    --------
    >>> from skfp.datasets.biogen_adme import load_solubility
    >>> dataset = load_solubility()
    >>> dataset  # doctest: +SKIP
    (['O=C(c1cccc2ccccc12)N1CCCC(C(=O)N2CCc3ccccc3C2)C1', ..., 'Cc1ccc2[nH]c(C3CN(C(=O)Cc4cccc5ccccc45)C3)nc2c1'], \
    array([1.751, ..., -0.523]))
    """
    df = fetch_dataset(
        data_dir,
        dataset_name="Biogen_ADME_Solubility_v2",
        filename="solubility.csv",
        verbose=verbose,
        force_update=force_update,
    )
    return df if as_frame else get_mol_strings_and_labels(df)


@validate_params(
    {
        "data_dir": [None, str, os.PathLike],
        "as_frame": ["boolean"],
        "verbose": ["boolean"],
        "force_update": ["boolean"],
    },
    prefer_skip_nested_validation=True,
)
def load_hppb(
    data_dir: str | os.PathLike | None = None,
    as_frame: bool = False,
    verbose: bool = False,
    force_update: bool = False,
) -> pd.DataFrame | tuple[list[str], np.ndarray]:
    r"""
    Load the hPPB dataset from the Biogen ADME benchmark.

    The task is to predict the log10 of human plasma protein binding
    (% unbound) of molecules [1]_.

    Note that this dataset is not limited to the Biogen public set of 3521 compounds.
    To increase chemical diversity, the authors merged in ChEMBL compounds with
    published experimental values.

    ==================   =================
    Tasks                                1
    Task type                   regression
    Total samples                     1794
    Recommended split    predefined random
    Recommended metric                 MAE
    ==================   =================

    Parameters
    ----------
    data_dir : {None, str, path-like}, default=None
        Path to the root data directory. If ``None``, currently set scikit-learn directory
        is used, by default `$HOME/scikit_learn_data`.

    as_frame : bool, default=False
        If True, returns the raw DataFrame with columns: "SMILES", "label". Otherwise,
        returns SMILES as list of strings, and labels as a NumPy array (1D float vector).

    verbose : bool, default=False
        If True, progress bar will be shown for downloading or loading files.

    force_update : bool, default=False
        If True, always re-download the dataset from HuggingFace Hub, even if
        it is already present locally. If False, the dataset is downloaded only
        if it is not yet available locally.

    Returns
    -------
    data : pd.DataFrame or tuple(list[str], np.ndarray)
        Depending on the ``as_frame`` argument, one of:
        - Pandas DataFrame with columns: "SMILES", "label"
        - tuple of: list of strings (SMILES), NumPy array (labels)

    References
    ----------
    .. [1] `Fang, Cheng, et al.
        "Prospective Validation of Machine Learning Algorithms for Absorption,
        Distribution, Metabolism, and Excretion Prediction: An Industrial Perspective"
        J. Chem. Inf. Model. 2023, 63, 11, 3263-3274
        <https://doi.org/10.1021/acs.jcim.3c00160>`_

    Examples
    --------
    >>> from skfp.datasets.biogen_adme import load_hppb
    >>> dataset = load_hppb()
    >>> dataset  # doctest: +SKIP
    (['Cc1nn(-c2ccc(F)cc2)c(NS(=O)(=O)c2ccc(C#N)cc2)c1C(=O)N[C@@H](C)C(C)(C)C', ..., 'CC(C)(O)c1ccc(Nc2nc3cc(C#N)ccc3[nH]2)cc1'], \
    array([0.64, ..., 0.857]))
    """
    df = fetch_dataset(
        data_dir,
        dataset_name="Biogen_ADME_hPPB_v2",
        filename="hppb.csv",
        verbose=verbose,
        force_update=force_update,
    )
    return df if as_frame else get_mol_strings_and_labels(df)


@validate_params(
    {
        "data_dir": [None, str, os.PathLike],
        "as_frame": ["boolean"],
        "verbose": ["boolean"],
        "force_update": ["boolean"],
    },
    prefer_skip_nested_validation=True,
)
def load_rppb(
    data_dir: str | os.PathLike | None = None,
    as_frame: bool = False,
    verbose: bool = False,
    force_update: bool = False,
) -> pd.DataFrame | tuple[list[str], np.ndarray]:
    r"""
    Load the rPPB dataset from the Biogen ADME benchmark.

    The task is to predict the log10 of rat plasma protein binding
    (% unbound) of molecules [1]_.

    Note that this dataset is not limited to the Biogen public set of 3521 compounds.
    To increase chemical diversity, the authors merged in ChEMBL compounds with
    published experimental values.

    ==================   =================
    Tasks                                1
    Task type                   regression
    Total samples                      875
    Recommended split    predefined random
    Recommended metric                 MAE
    ==================   =================

    Parameters
    ----------
    data_dir : {None, str, path-like}, default=None
        Path to the root data directory. If ``None``, currently set scikit-learn directory
        is used, by default `$HOME/scikit_learn_data`.

    as_frame : bool, default=False
        If True, returns the raw DataFrame with columns: "SMILES", "label". Otherwise,
        returns SMILES as list of strings, and labels as a NumPy array (1D float vector).

    verbose : bool, default=False
        If True, progress bar will be shown for downloading or loading files.

    force_update : bool, default=False
        If True, always re-download the dataset from HuggingFace Hub, even if
        it is already present locally. If False, the dataset is downloaded only
        if it is not yet available locally.

    Returns
    -------
    data : pd.DataFrame or tuple(list[str], np.ndarray)
        Depending on the ``as_frame`` argument, one of:
        - Pandas DataFrame with columns: "SMILES", "label"
        - tuple of: list of strings (SMILES), NumPy array (labels)

    References
    ----------
    .. [1] `Fang, Cheng, et al.
        "Prospective Validation of Machine Learning Algorithms for Absorption,
        Distribution, Metabolism, and Excretion Prediction: An Industrial Perspective"
        J. Chem. Inf. Model. 2023, 63, 11, 3263-3274
        <https://doi.org/10.1021/acs.jcim.3c00160>`_

    Examples
    --------
    >>> from skfp.datasets.biogen_adme import load_rppb
    >>> dataset = load_rppb()
    >>> dataset  # doctest: +SKIP
    (['CC(C)[C@@](C)(O)[C@@H]1CN(c2nc(-c3[nH]nc4ncccc34)c(F)cc2Cl)CCN1', ..., 'CCC[C@H](c1ccc(C(=O)O)c(Oc2cccc(Cl)c2)c1)N1CCC[C@H](n2cc(C)c(=O)[nH]c2=O)C1'], \
    array([0.622, ..., 0.204]))
    """
    df = fetch_dataset(
        data_dir,
        dataset_name="Biogen_ADME_rPPB_v2",
        filename="rppb.csv",
        verbose=verbose,
        force_update=force_update,
    )
    return df if as_frame else get_mol_strings_and_labels(df)


@validate_params(
    {
        "data_dir": [None, str, os.PathLike],
        "as_frame": ["boolean"],
        "verbose": ["boolean"],
        "force_update": ["boolean"],
    },
    prefer_skip_nested_validation=True,
)
def load_rlm_clint(
    data_dir: str | os.PathLike | None = None,
    as_frame: bool = False,
    verbose: bool = False,
    force_update: bool = False,
) -> pd.DataFrame | tuple[list[str], np.ndarray]:
    r"""
    Load the RLM CLint dataset from the Biogen ADME benchmark.

    The task is to predict the log10 of rat liver microsomal intrinsic
    clearance (RLM CLint, in mL/min/kg) of molecules [1]_.

    ==================   =================
    Tasks                                1
    Task type                   regression
    Total samples                     3053
    Recommended split    predefined random
    Recommended metric                 MAE
    ==================   =================

    Parameters
    ----------
    data_dir : {None, str, path-like}, default=None
        Path to the root data directory. If ``None``, currently set scikit-learn directory
        is used, by default `$HOME/scikit_learn_data`.

    as_frame : bool, default=False
        If True, returns the raw DataFrame with columns: "SMILES", "label". Otherwise,
        returns SMILES as list of strings, and labels as a NumPy array (1D float vector).

    verbose : bool, default=False
        If True, progress bar will be shown for downloading or loading files.

    force_update : bool, default=False
        If True, always re-download the dataset from HuggingFace Hub, even if
        it is already present locally. If False, the dataset is downloaded only
        if it is not yet available locally.

    Returns
    -------
    data : pd.DataFrame or tuple(list[str], np.ndarray)
        Depending on the ``as_frame`` argument, one of:
        - Pandas DataFrame with columns: "SMILES", "label"
        - tuple of: list of strings (SMILES), NumPy array (labels)

    References
    ----------
    .. [1] `Fang, Cheng, et al.
        "Prospective Validation of Machine Learning Algorithms for Absorption,
        Distribution, Metabolism, and Excretion Prediction: An Industrial Perspective"
        J. Chem. Inf. Model. 2023, 63, 11, 3263-3274
        <https://doi.org/10.1021/acs.jcim.3c00160>`_

    Examples
    --------
    >>> from skfp.datasets.biogen_adme import load_rlm_clint
    >>> dataset = load_rlm_clint()
    >>> dataset  # doctest: +SKIP
    (['Cc1nc(C2CCNCC2)cc(N(C)C)n1', ..., 'CC(=O)N1CCC(Nc2ncnc3cc(-c4ccc(Br)cc4)sc23)CC1'], \
    array([1.028, ..., 1.636]))
    """
    df = fetch_dataset(
        data_dir,
        dataset_name="Biogen_ADME_RLM_CLint_v2",
        filename="rlm_clint.csv",
        verbose=verbose,
        force_update=force_update,
    )
    return df if as_frame else get_mol_strings_and_labels(df)
