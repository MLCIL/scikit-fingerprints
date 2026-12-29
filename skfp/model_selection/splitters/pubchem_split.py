import json
import math
import sys
import threading
import time
import warnings
from collections import defaultdict
from collections.abc import Callable, Sequence
from http.client import HTTPException
from numbers import Integral
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import urlopen

from joblib import parallel_config
from joblib.parallel import effective_n_jobs
from rdkit.Chem import Mol, MolFromSmiles, MolToInchiKey
from sklearn.utils._param_validation import (
    Interval,
    RealNotInt,
    StrOptions,
    validate_params,
)

from skfp.model_selection.splitters.utils import (
    ensure_nonempty_subset,
    split_additional_data,
    validate_train_test_split_sizes,
    validate_train_valid_test_split_sizes,
)
from skfp.utils import no_rdkit_logs
from skfp.utils.functions import get_data_from_indices
from skfp.utils.parallel import run_in_parallel
from skfp.utils.validators import ensure_smiles

_PUG_URL = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound"
_LITERATURE_URL = "https://pubchem.ncbi.nlm.nih.gov/sdq/sphinxql.cgi"

# number of molecules in a single batched request
_BATCH_SIZE = 100

# number of publications returned in a single request
_MAX_PUBLICATIONS = 1000

# PubChem allows at most 5 requests per second, this limit is shared by all threads
_MIN_REQUEST_INTERVAL = 0.2
_request_lock = threading.Lock()
_last_request_time = -math.inf


@validate_params(
    {
        "data": ["array-like"],
        "additional_data": ["tuple"],
        "train_size": [
            Interval(RealNotInt, 0, 1, closed="neither"),
            Interval(Integral, 1, None, closed="left"),
            None,
        ],
        "test_size": [
            Interval(RealNotInt, 0, 1, closed="neither"),
            Interval(Integral, 1, None, closed="left"),
            None,
        ],
        "not_found_behavior": [StrOptions({"train", "test", "remove"})],
        "return_type": ["same_as_input", "indices", "dataframe"],
        "n_jobs": [Integral, None],
    },
    prefer_skip_nested_validation=True,
)
def pubchem_train_test_split(
    data: Sequence[str | Mol],
    *additional_data: Sequence,
    train_size: float | None = None,
    test_size: float | None = None,
    not_found_behavior: str = "test",
    return_indices: bool = False,
    n_jobs: int = 5,
    n_retries: int = 3,
    verbose: int = 0,
) -> (
    tuple[Sequence[str | Mol], Sequence[str | Mol], Sequence[Sequence[Any]]]
    | tuple[Sequence, ...]
    | tuple[Sequence[int], Sequence[int]]
):
    """
    Split using PubChem literature data.

    This is a time (chronological) split, using first literature date in PubChem
    available for each molecule. Molecules are partitioned deterministically, with
    the newest ones assigned to the test subset and the rest to the training subset.

    In case of no data available (no literature or no PubChem entry) the behavior
    is governed by the ``not_found_behavior`` parameter. Full DataFrame with columns
    ``["SMILES", "split", "year"]`` can also be returned.

    Note that this split can be very slow for large number of molecules, since requests
    to PubChem frequently fail due to the "servers overloaded" error.

    The split fractions (train_size, test_size) must sum to 1.

    Parameters
    ----------
    data : sequence
        A sequence representing either SMILES strings or RDKit ``Mol`` objects.

    additional_data: list[sequence]
        Additional sequences to be split alongside the main data (e.g., labels or feature vectors).

    train_size : float, default=None
        The fraction of data to be used for the train subset. If None, it is set to 1 - test_size.
        If test_size is also None, it will be set to 0.8.

    test_size : float, default=None
        The fraction of data to be used for the test subset. If None, it is set to 1 - train_size.
        If train_size is also None, it will be set to 0.2.

    not_found_behavior : {"train", "test", "remove"}, default="test"
        What to do with molecules not found in PubChem, or if molecule does not have
        any literature data available. Such molecules can be put into train set,
        test set, or removed altogether.

    return_indices : bool, default=False
        Whether the method should return the input object subsets, i.e. SMILES strings
        or RDKit ``Mol`` objects, or only the indices of the subsets instead of the data.

    n_retries : int, default=3
        defines the number of re-requests to the PubChem REST API in case of errors
        during a request.

    n_jobs : int, default=5
        The number of jobs to run in parallel for fetching data from PubChem. Note that
        since those are requests relying on I/O, threads are used instead of processes.
        At most 5 requests per second are made to avoid throttling, which limits
        parallelism even if high ``n_jobs`` is set.

    verbose : int, default=0
        Controls the verbosity when fetching data from PubChem.

    Returns
    -------
    subsets : tuple[list, list, ...]
        Tuple with train-test subsets of provided arrays. First two are lists of SMILES
        strings or RDKit ``Mol`` objects, depending on the input type. If ``return_indices``
        is True, lists of indices are returned instead of actual data.

    References
    ----------
    .. [1] `Kim S, Thiessen PA, Cheng T, Yu B, Bolton EE.
        "An update on PUG-REST: RESTful interface for programmatic access to PubChem."
        Nucleic Acids Res. 2018 Jul 2;46(W1):W563-W570.
        <https://doi.org/10.1093/nar/gky294>`_

    Examples
    --------
    >>> from skfp.model_selection.splitters import pubchem_train_test_split
    >>> smiles = ['CCO', 'CCN', 'CCC', 'CCCl', 'CCBr', 'CCI', 'CCF', 'CC=O']
    >>> train_smiles, test_smiles = pubchem_train_test_split(
    ...     smiles, train_size=0.75, test_size=0.25, n_jobs=1, n_retries=1
    ... )
    >>> train_smiles
    ['CCCl', 'CCI', 'CCO', 'CCN', 'CCBr', 'CCC']
    """
    years = _get_pubchem_years(data, n_jobs, n_retries, verbose)

    idxs_with_year = [(year, i) for i, year in enumerate(years) if year is not None]
    idxs_with_year.sort()
    idxs_with_year = [i for year, i in idxs_with_year]

    idxs_no_year = [i for i, year in enumerate(years) if year is None]

    train_size, test_size = validate_train_test_split_sizes(
        train_size, test_size, len(idxs_with_year)
    )

    train_idxs = idxs_with_year[:train_size]
    test_idxs = idxs_with_year[train_size:]

    if not_found_behavior == "train":
        train_idxs.extend(idxs_no_year)
    elif not_found_behavior == "test":
        test_idxs.extend(idxs_no_year)

    ensure_nonempty_subset(train_idxs, "train")
    ensure_nonempty_subset(test_idxs, "test")

    if return_indices:
        train_subset = train_idxs
        test_subset = test_idxs
    else:
        train_subset = get_data_from_indices(data, train_idxs)
        test_subset = get_data_from_indices(data, test_idxs)

    if additional_data:
        additional_data_split = split_additional_data(
            list(additional_data), train_idxs, test_idxs
        )
        return train_subset, test_subset, *additional_data_split
    else:
        return train_subset, test_subset


@validate_params(
    {
        "data": ["array-like"],
        "additional_data": ["tuple"],
        "train_size": [
            Interval(RealNotInt, 0, 1, closed="neither"),
            Interval(Integral, 1, None, closed="left"),
            None,
        ],
        "valid_size": [
            Interval(RealNotInt, 0, 1, closed="neither"),
            Interval(Integral, 1, None, closed="left"),
            None,
        ],
        "test_size": [
            Interval(RealNotInt, 0, 1, closed="neither"),
            Interval(Integral, 1, None, closed="left"),
            None,
        ],
        "not_found_behavior": [StrOptions({"train", "test", "remove"})],
        "return_type": ["same_as_input", "indices", "dataframe"],
        "n_jobs": [Integral, None],
    },
    prefer_skip_nested_validation=True,
)
def pubchem_train_valid_test_split(
    data: Sequence[str | Mol],
    *additional_data: Sequence,
    train_size: float | None = None,
    valid_size: float | None = None,
    test_size: float | None = None,
    not_found_behavior: str = "test",
    return_indices: bool = False,
    n_retries: int = 3,
    n_jobs: int = 5,
    verbose: int = 1,
) -> (
    tuple[
        Sequence[str | Mol],
        Sequence[str | Mol],
        Sequence[str | Mol],
        Sequence[Sequence[Any]],
    ]
    | tuple[Sequence, ...]
    | tuple[Sequence[int], Sequence[int], Sequence[int]]
):
    """
    Split using PubChem literature data.

    This is a time (chronological) split, using first literature date in PubChem
    available for each molecule. Molecules are partitioned deterministically, with
    the newest ones assigned to the test subset and the rest to the training subset.

    In case of no data available (no literature or no PubChem entry) the behavior
    is governed by the ``not_found_behavior`` parameter. Full DataFrame with columns
    ``["SMILES", "split", "year"]`` can also be returned.

    Note that this split can be very slow for large number of molecules, since requests
    to PubChem frequently fail due to the "servers overloaded" error.

    The split fractions (train_size, valid_size, test_size) must sum to 1.

    Parameters
    ----------
    data : sequence
        A sequence representing either SMILES strings or RDKit ``Mol`` objects.

    additional_data: sequence
        Additional sequences to be split alongside the main data, e.g. labels.

    train_size : float, default=None
        The fraction of data to be used for the train subset. If None, it is set
        to 1 - test_size - valid_size. If valid_size is not provided, train_size
        is set to 1 - test_size. If train_size, test_size and valid_size aren't
        set, train_size is set to 0.8.

    valid_size : float, default=None
        The fraction of data to be used for the test subset. If None, it is set
        to 1 - train_size - valid_size. If train_size, test_size and valid_size
        aren't set, train_size is set to 0.1.

    test_size : float, default=None
        The fraction of data to be used for the validation subset. If None, it is
        set to 1 - train_size - valid_size. If valid_size is not provided, test_size
        is set to 1 - train_size. If train_size, test_size and valid_size aren't set,
        test_size is set to 0.1.

    not_found_behavior : {"train", "test", "remove"}, default="test"
        What to do with molecules not found in PubChem, or if molecule does not have
        any literature data available. Such molecules can be put into train set,
        test set, or removed altogether.

    return_indices : bool, default=False
        Whether the method should return the input object subsets, i.e. SMILES strings
        or RDKit ``Mol`` objects, or only the indices of the subsets instead of the data.

    return_indices : bool, default=False
        Whether the method should return the input object subsets, i.e. SMILES strings
        or RDKit `Mol` objects, or only the indices of the subsets instead of the data.

    n_retries : int, default=3
        Define number of request retries to the PubChem REST API in case of errors
        during a request.

    n_jobs : int, default=5
        The number of jobs to run in parallel for fetching data from PubChem. Note that
        since those are requests relying on I/O, threads are used instead of processes.
        At most 5 requests per second are made to avoid throttling, which limits
        parallelism even if high ``n_jobs`` is set.

    verbose : int, default=0
        Controls the verbosity when fetching data from PubChem.

    Returns
    -------
    subsets : tuple[list, list, ...]
        Tuple with train-valid-test subsets of provided arrays. First three are lists of
        SMILES strings or RDKit ``Mol`` objects, depending on the input type. If ``return_indices``
        is True, lists of indices are returned instead of actual data.

    References
    ----------
    .. [1] `Kim S, Thiessen PA, Cheng T, Yu B, Bolton EE.
        "An update on PUG-REST: RESTful interface for programmatic access to PubChem."
        Nucleic Acids Res. 2018 Jul 2;46(W1):W563-W570.
        <https://doi.org/10.1093/nar/gky294>`_

    Examples
    --------
    >>> from skfp.model_selection.splitters import pubchem_train_valid_test_split
    >>> smiles = ['CCO', 'CCN', 'CCC', 'CCCl', 'CCBr', 'CCI', 'CCF', 'CC=O']
    >>> train_smiles, valid_smiles, test_smiles = pubchem_train_valid_test_split(
    ...     smiles, train_size=0.5, valid_size=0.25, test_size=0.25, n_jobs=1, n_retries=1, verbose=0
    ... )
    >>> train_smiles
    ['CCCl', 'CCI', 'CCO', 'CCN']
    """
    years = _get_pubchem_years(data, n_jobs, n_retries, verbose)

    idxs_with_year = [(year, i) for i, year in enumerate(years) if year is not None]
    idxs_with_year.sort()
    idxs_with_year = [i for year, i in idxs_with_year]

    idxs_no_year = [i for i, year in enumerate(years) if year is None]

    train_size, valid_size, test_size = validate_train_valid_test_split_sizes(
        train_size, valid_size, test_size, len(data)
    )

    train_idxs = idxs_with_year[:train_size]
    valid_idxs = idxs_with_year[train_size : train_size + valid_size]
    test_idxs = idxs_with_year[train_size + valid_size :]

    if not_found_behavior == "train":
        train_idxs.extend(idxs_no_year)
    elif not_found_behavior == "test":
        test_idxs.extend(idxs_no_year)

    if return_indices:
        train_subset = train_idxs
        valid_subset = valid_idxs
        test_subset = test_idxs
    else:
        train_subset = get_data_from_indices(data, train_idxs)
        valid_subset = get_data_from_indices(data, valid_idxs)
        test_subset = get_data_from_indices(data, test_idxs)

    ensure_nonempty_subset(train_subset, "train")
    ensure_nonempty_subset(valid_subset, "validation")
    ensure_nonempty_subset(test_subset, "test")

    if additional_data:
        additional_data_split = split_additional_data(
            list(additional_data), train_idxs, valid_idxs, test_idxs
        )
        return train_subset, valid_subset, test_subset, *additional_data_split
    else:
        return train_subset, valid_subset, test_subset


def _get_pubchem_years(
    data: Sequence[str | Mol], n_jobs: int, n_retries: int, verbosity: int
) -> list[int | None]:
    """
    Get first literature publication year from PubChem for a list of molecules, either
    as SMILES strings or RDKit Mol objects.
    """
    if n_retries == -1:
        n_retries = sys.maxsize
    n_jobs = min(effective_n_jobs(n_jobs), 5)

    data = ensure_smiles(data)
    unique_smiles = list(dict.fromkeys(data))

    # requests are I/O bound, and threads can share the request rate limit
    with parallel_config(backend="threading"):
        if verbosity > 0:
            print("Converting SMILES to CIDs")
        smiles_to_cid = _get_cids(unique_smiles, n_jobs, n_retries, verbosity)

        if verbosity > 0:
            print("Searching for literature data")
        unique_cids = sorted({cid for cid in smiles_to_cid.values() if cid})
        cid_to_year: dict[str, int] = {}
        for years in run_in_parallel(
            _get_earliest_publication_years,
            unique_cids,
            n_jobs,
            batch_size=_BATCH_SIZE,
            verbose=verbosity,
            n_retries=n_retries,
        ):
            cid_to_year.update(years)

    cids = [smiles_to_cid[smiles] for smiles in data]
    return [cid_to_year.get(cid) if cid else None for cid in cids]


def _get_cids(
    smiles_list: list[str], n_jobs: int, n_retries: int, verbosity: int
) -> dict[str, str | None]:
    """
    Get PubChem CIDs for SMILES strings, or None for molecules that cannot be found.

    PubChem allows only a single SMILES per request, but many InChIKeys. We use those
    first, and SMILES only if InChIKey does not identify exactly one compound.
    """
    with no_rdkit_logs():
        mols = [MolFromSmiles(smiles) for smiles in smiles_list]
        inchikeys = [MolToInchiKey(mol) if mol else "" for mol in mols]

    inchikey_to_cids: dict[str, list[str]] = defaultdict(list)
    for batch_result in run_in_parallel(
        _get_cids_for_inchikeys,
        sorted({key for key in inchikeys if key}),
        n_jobs,
        batch_size=_BATCH_SIZE,
        verbose=verbosity,
        n_retries=n_retries,
    ):
        inchikey_to_cids.update(batch_result)

    result: dict[str, str | None] = {}
    ambiguous = []
    for smiles, inchikey in zip(smiles_list, inchikeys, strict=True):
        cids = inchikey_to_cids[inchikey]
        if len(cids) == 1:
            result[smiles] = cids[0]
        else:
            ambiguous.append(smiles)

    ambiguous_cids = run_in_parallel(
        _get_cid_for_smiles,
        ambiguous,
        n_jobs,
        single_element_func=True,
        verbose=verbosity,
        n_retries=n_retries,
        verbosity=verbosity,
    )
    result.update(zip(ambiguous, ambiguous_cids, strict=True))
    return result


def _get_cids_for_inchikeys(
    inchikeys: Sequence[str], n_retries: int
) -> dict[str, list[str]]:
    """
    Get all PubChem CIDs for each InChIKey. Keys that are not found are omitted.
    """
    try:
        properties = _request_json(
            f"{_PUG_URL}/inchikey/property/InChIKey/JSON",
            parse=lambda response: response["PropertyTable"]["Properties"],
            n_retries=n_retries,
            data=urlencode({"inchikey": ",".join(inchikeys)}).encode(),
        )
    except HTTPError as err:
        if err.code in {400, 404}:
            return {}  # no InChIKey was found
        raise

    result: dict[str, list[str]] = defaultdict(list)
    for entry in properties:
        if entry.get("InChIKey"):
            result[entry["InChIKey"]].append(str(entry["CID"]))
    return result


def _get_cid_for_smiles(smiles: str, n_retries: int, verbosity: int) -> str | None:
    """
    Get PubChem CID from SMILES, or None if molecule cannot be found.
    """
    # pass SMILES as a query argument, since "/" is not allowed in the URL path
    url = f"{_PUG_URL}/smiles/cids/JSON?{urlencode({'smiles': smiles})}"
    try:
        cid = _request_json(
            url,
            parse=lambda response: response["IdentifierList"]["CID"][0],
            n_retries=n_retries,
        )
    except HTTPError as err:
        if err.code in {400, 404}:
            # invalid or unknown molecule
            if verbosity > 0:
                warnings.warn(f"PubChem could not find {smiles}, status {err.code}")
            return None
        raise
    return str(cid) if cid else None


def _get_earliest_publication_years(
    cids: Sequence[str], n_retries: int
) -> dict[str, int]:
    """
    Get the year of the earliest publication from PubChem for each CID. Molecules
    without publications are omitted.

    Publications for all molecules are sorted by date, and we get the earliest ones.
    Molecules found there are then removed, and we repeat this for the remaining ones.
    """
    years: dict[str, int] = {}
    remaining = set(cids)

    while remaining:
        query = {
            "select": "articlepubdate",
            "collection": "literature",
            "where": {"ands": [{"cid": ",".join(sorted(remaining))}]},
            "order": ["articlepubdate,asc"],
            "start": 0,
            "limit": _MAX_PUBLICATIONS,
            "nullatbottom": 1,
        }
        params = {"infmt": "json", "outfmt": "json", "query": json.dumps(query)}
        rows = _request_json(
            f"{_LITERATURE_URL}?{urlencode(params)}",
            parse=lambda response: response["SDQOutputSet"][0]["rows"],
            n_retries=n_retries,
        )

        # rows are sorted by date, so the first one for each molecule is the earliest
        num_found = len(years)
        for row in rows:
            if row.get("articlepubdate"):
                year = int(row["articlepubdate"][:4])
                for cid in row["matches"].split("|"):
                    years.setdefault(cid, year)

        remaining -= years.keys()
        if len(rows) < _MAX_PUBLICATIONS or len(years) == num_found:
            break  # no more publications with dates

    return years


def _request_json(
    url: str,
    parse: Callable[[Any], Any],
    n_retries: int,
    data: bytes | None = None,
) -> Any:
    """
    Send request to PubChem and parse JSON response, retrying if server is overloaded
    or network is unstable. Client errors, e.g. molecule not found, are raised as
    ``HTTPError`` without retrying.
    """
    error: Exception | None = None
    for _ in range(n_retries):
        _wait_for_rate_limit()
        try:
            with urlopen(url, data=data, timeout=30) as response:  # noqa: S310
                return parse(json.load(response))
        except HTTPError as err:
            if err.code < 500 and err.code != 429:
                raise
            error = err
        except (OSError, HTTPException, ValueError, KeyError, IndexError) as err:
            # network error, timeout, or malformed response
            error = err
        time.sleep(1)

    raise RuntimeError(
        f"PubChem request failed after {n_retries} retries, last error: {error!r}"
    ) from error


def _wait_for_rate_limit() -> None:
    global _last_request_time  # noqa: PLW0603
    with _request_lock:
        wait_time = _last_request_time + _MIN_REQUEST_INTERVAL - time.monotonic()
        if wait_time > 0:
            time.sleep(wait_time)
        _last_request_time = time.monotonic()
