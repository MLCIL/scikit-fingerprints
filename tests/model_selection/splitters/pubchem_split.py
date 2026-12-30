import json
import time
from io import BytesIO
from unittest.mock import patch
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlparse

import numpy as np
import pytest
from numpy.testing import assert_equal
from rdkit import Chem
from rdkit.Chem import Mol

from skfp.model_selection.splitters.pubchem_split import (
    _get_cid_for_smiles,
    _get_cids_for_inchikeys,
    _get_earliest_publication_years,
    _get_pubchem_years,
    pubchem_train_test_split,
    pubchem_train_valid_test_split,
)


def _response(content) -> BytesIO:
    return BytesIO(json.dumps(content).encode())


def _publications(rows: list[dict]) -> BytesIO:
    return _response({"SDQOutputSet": [{"rows": rows}]})


def _http_error(code: int, content) -> HTTPError:
    return HTTPError("https://example.com", code, "error", {}, _response(content))  # type: ignore[arg-type]


@pytest.fixture
def varied_mols() -> list[str]:
    return [
        "c1ccccc1",
        "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O",
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
        "[Na+].[Cl-]",
        "c1ncccc1[C@@H]2CCCN2C",
        "OC2(C(c1ccc(OC)cc1)CN(C)C)CCCCC2",
        "ClC1=CC2=C(N=C(NC)C[N+]([O-])=C2C3=CC=CC=C3)C=C1",
        "O=C1CC2(CCCC2)CC(=O)N1CCCCN1CCN(c2ncccn2)CC1",
        "CC1OC(C)OC(C)O1",
        r"N\1=C(\c3c(Sc2c/1cccc2)cccc3)N4CCN(CCOCCO)CC4",
    ]


@pytest.fixture
def varied_mols_years() -> list[int | None]:
    return [1860, 1985, 1851, 1851, None, 1983, 1863, 1979, 1882, 1983]


@patch("skfp.model_selection.splitters.pubchem_split.urlopen")
def test_get_cid_for_smiles_with_proper_smiles(mock):
    proper_smiles = "Cc1cc(cc(c1)Oc2ccc(cc2Br)Cc3c4ccnnc4[nH]n3)C#N"
    mock.return_value = _response({"IdentifierList": {"CID": [25058138]}})

    cid = _get_cid_for_smiles(proper_smiles, 1, verbosity=0)
    assert_equal(cid, "25058138")


@patch("skfp.model_selection.splitters.pubchem_split.urlopen")
def test_get_cid_for_smiles_with_wrong_smiles(mock):
    smiles_that_cannot_be_standarized = "c1ccccc12cCc4"
    fault = {
        "Fault": {
            "Code": "PUGREST.BadRequest",
            "Message": "Unable to standardize the given structure...",
            "Details": [
                "Record 1: Error: Unable to convert input into a compound object"
            ],
        }
    }
    mock.side_effect = _http_error(400, fault)

    cid = _get_cid_for_smiles(smiles_that_cannot_be_standarized, 1, verbosity=0)
    assert cid is None


@patch("skfp.model_selection.splitters.pubchem_split.urlopen")
def test_get_cid_for_smiles_with_no_existing_smiles(mock):
    smiles_not_exists = "C[Fe](C)(C)OC(C)=O"
    mock.return_value = _response({"IdentifierList": {"CID": [0]}})

    cid = _get_cid_for_smiles(smiles_not_exists, 1, verbosity=0)
    assert cid is None


@patch("skfp.model_selection.splitters.pubchem_split.time.sleep")
@patch("skfp.model_selection.splitters.pubchem_split.urlopen")
def test_get_cid_for_smiles_retries(mock, mock_sleep):
    mock.side_effect = [
        _http_error(503, {}),
        URLError("no network"),
        TimeoutError(),
        BytesIO(b"not a JSON"),
        _response({"IdentifierList": {"CID": [702]}}),
    ]
    assert_equal(_get_cid_for_smiles("CCO", 5, verbosity=0), "702")
    assert_equal(mock.call_count, 5)


@patch("skfp.model_selection.splitters.pubchem_split.time.sleep")
@patch("skfp.model_selection.splitters.pubchem_split.urlopen")
def test_get_cid_for_smiles_retries_exceeded(mock, mock_sleep):
    mock.side_effect = URLError("no network")
    with pytest.raises(RuntimeError, match="after 2 retries, last error.*no network"):
        _get_cid_for_smiles("CCO", 2, verbosity=0)


@patch("skfp.model_selection.splitters.pubchem_split.urlopen")
def test_get_cids_for_inchikeys(mock):
    properties = [
        {"CID": 1, "InChIKey": "A"},
        {"CID": 2, "InChIKey": "B"},
        {"CID": 3, "InChIKey": "B"},
    ]
    mock.return_value = _response({"PropertyTable": {"Properties": properties}})
    assert_equal(
        _get_cids_for_inchikeys(["A", "B", "C"], 1), {"A": ["1"], "B": ["2", "3"]}
    )

    mock.side_effect = _http_error(404, {})
    assert_equal(_get_cids_for_inchikeys(["C"], 1), {})


@patch("skfp.model_selection.splitters.pubchem_split.urlopen")
def test_get_earliest_publication_years(mock):
    rows: list[dict] = [
        {"articlepubdate": "1833-11", "matches": "1"},
        {"articlepubdate": "1900", "matches": "1|2"},
        {"articlepubdate": None, "matches": "3"},
    ]
    mock.return_value = _publications(rows)
    assert_equal(
        _get_earliest_publication_years(["1", "2", "3", "4"], 1), {"1": 1833, "2": 1900}
    )


@patch("skfp.model_selection.splitters.pubchem_split._MAX_PUBLICATIONS", 2)
@patch("skfp.model_selection.splitters.pubchem_split.urlopen")
def test_get_earliest_publication_years_multiple_rounds(mock):
    mock.side_effect = [
        _publications([{"articlepubdate": "1833", "matches": "1"}] * 2),
        _publications([{"articlepubdate": "1950", "matches": "2"}]),
    ]
    assert_equal(_get_earliest_publication_years(["1", "2"], 1), {"1": 1833, "2": 1950})
    # molecules already found should not be requested again
    query = json.loads(parse_qs(urlparse(mock.call_args.args[0]).query)["query"][0])
    assert_equal(query["where"], {"ands": [{"cid": "2"}]})


@patch("skfp.model_selection.splitters.pubchem_split.time.sleep")
@patch("skfp.model_selection.splitters.pubchem_split.urlopen")
def test_get_earliest_publication_years_retries(mock, mock_sleep):
    mock.side_effect = [
        _http_error(503, {}),
        TimeoutError(),
        _response({"error": "Server too busy"}),
        _publications([{"articlepubdate": "1833-11", "matches": "24261"}]),
    ]
    assert_equal(_get_earliest_publication_years(["24261"], 4), {"24261": 1833})


@patch("skfp.model_selection.splitters.pubchem_split.urlopen")
def test_get_earliest_publication_years_client_error(mock):
    mock.side_effect = _http_error(404, {})
    with pytest.raises(HTTPError):
        _get_earliest_publication_years(["24261"], 1)


@patch("skfp.model_selection.splitters.pubchem_split.urlopen")
def test_get_pubchem_years(mock):
    # ethanol is found by InChIKey, benzene is ambiguous, methane is unknown
    def respond(url, data=None, timeout=None):
        if "inchikey" in url:
            keys = {
                702: "LFQSCWFLJHTTHZ-UHFFFAOYSA-N",
                241: "UHOVQNZJYSORNB-UHFFFAOYSA-N",
                999: "UHOVQNZJYSORNB-UHFFFAOYSA-N",
            }
            properties = [{"CID": cid, "InChIKey": key} for cid, key in keys.items()]
            return _response({"PropertyTable": {"Properties": properties}})
        if "smiles" in url:
            cid = 241 if url.endswith("c1ccccc1") else 0
            return _response({"IdentifierList": {"CID": [cid]}})
        return _publications(
            [
                {"articlepubdate": "1851", "matches": "702"},
                {"articlepubdate": "1860", "matches": "241"},
            ]
        )

    mock.side_effect = respond
    years = _get_pubchem_years(["CCO", "c1ccccc1", "C", "CCO"], 2, 1, 0)
    assert_equal(years, [1851, 1860, None, 1851])
    # InChIKeys batch, 2 separate SMILES, publications batch
    assert_equal(mock.call_count, 4)


@patch("skfp.model_selection.splitters.pubchem_split.urlopen")
def test_requests_rate_limit(mock):
    mock.side_effect = [_publications([]) for _ in range(4)]
    start = time.monotonic()
    for _ in range(4):
        _get_earliest_publication_years(["1"], 1)
    assert time.monotonic() - start >= 0.55


@patch("skfp.model_selection.splitters.pubchem_split.urlopen")
def test_get_cid_for_smiles_escapes_smiles(mock):
    mock.return_value = _response({"IdentifierList": {"CID": [62695]}})
    assert_equal(_get_cid_for_smiles("C/C=C/C#N", 1, verbosity=0), "62695")
    assert mock.call_args.args[0].endswith("?smiles=C%2FC%3DC%2FC%23N")


@patch("skfp.model_selection.splitters.pubchem_split._get_pubchem_years")
def test_pubchem_train_test_split_default(mock, varied_mols_years, varied_mols):
    mock.return_value = varied_mols_years
    train, test = pubchem_train_test_split(varied_mols, return_indices=False)

    assert_equal(len(train) + len(test), len(varied_mols))
    assert_equal(len(train), 7)
    assert_equal(len(test), 3)


@patch("skfp.model_selection.splitters.pubchem_split._get_pubchem_years")
def test_pubchem_train_valid_test_split_default(mock, varied_mols_years, varied_mols):
    mock.return_value = varied_mols_years
    train, valid, test = pubchem_train_valid_test_split(
        varied_mols, return_indices=False
    )

    assert_equal(len(train) + len(valid) + len(test), len(varied_mols))
    assert_equal(len(train), 8)
    assert_equal(len(valid), 1)
    assert_equal(len(test), 1)


@patch("skfp.model_selection.splitters.pubchem_split._get_pubchem_years")
def test_pubchem_train_test_split_returns_molecules(
    mock, varied_mols_years, varied_mols
):
    mock.return_value = varied_mols_years
    mols = [Chem.MolFromSmiles(s) for s in varied_mols]
    train, test = pubchem_train_test_split(mols, return_indices=False)

    assert all(isinstance(m, Mol) for m in train)
    assert all(isinstance(m, Mol) for m in test)


@patch("skfp.model_selection.splitters.pubchem_split._get_pubchem_years")
def test_pubchem_train_test_split_return_indices(mock, varied_mols_years, varied_mols):
    mock.return_value = varied_mols_years
    mols = [Chem.MolFromSmiles(s) for s in varied_mols]
    train_idx, test_idx = pubchem_train_test_split(mols, return_indices=True)

    assert all(isinstance(idx, int) for idx in train_idx)
    assert all(isinstance(idx, int) for idx in test_idx)


@patch("skfp.model_selection.splitters.pubchem_split._get_pubchem_years")
def test_pubchem_train_valid_test_split_returns_molecules(
    mock, varied_mols_years, varied_mols
):
    mock.return_value = varied_mols_years
    mols = [Chem.MolFromSmiles(s) for s in varied_mols]
    train, valid, test = pubchem_train_valid_test_split(mols, return_indices=False)

    assert all(isinstance(m, Mol) for m in train)
    assert all(isinstance(m, Mol) for m in valid)
    assert all(isinstance(m, Mol) for m in test)


@patch("skfp.model_selection.splitters.pubchem_split._get_pubchem_years")
def test_pubchem_train_valid_test_split_return_indices(
    mock, varied_mols_years, varied_mols
):
    mock.return_value = varied_mols_years
    mols = [Chem.MolFromSmiles(s) for s in varied_mols]
    train_idx, valid_idx, test_idx = pubchem_train_valid_test_split(
        mols, return_indices=True
    )

    assert all(isinstance(idx, int) for idx in train_idx)
    assert all(isinstance(idx, int) for idx in valid_idx)
    assert all(isinstance(idx, int) for idx in test_idx)


@patch("skfp.model_selection.splitters.pubchem_split._get_pubchem_years")
def test_pubchem_train_valid_test_split_not_found_behaviour_train(
    mock, varied_mols_years, varied_mols
):
    mock.return_value = varied_mols_years
    train, valid, test = pubchem_train_valid_test_split(
        varied_mols,
        not_found_behavior="train",
        train_size=0.6,
        valid_size=0.2,
        test_size=0.2,
    )

    assert_equal(len(train) + len(valid) + len(test), len(varied_mols_years))
    assert_equal(len(train), 7)
    assert_equal(len(valid), 2)
    assert_equal(len(test), 1)


@patch("skfp.model_selection.splitters.pubchem_split._get_pubchem_years")
def test_pubchem_train_test_split_not_found_behaviour_train(
    mock, varied_mols_years, varied_mols
):
    mock.return_value = varied_mols_years
    train, test = pubchem_train_test_split(varied_mols, not_found_behavior="train")

    assert_equal(len(train) + len(test), len(varied_mols))
    assert_equal(len(train), 8)
    assert_equal(len(test), 2)


@patch("skfp.model_selection.splitters.pubchem_split._get_pubchem_years")
def test_pubchem_train_valid_test_split_not_found_behaviour_remove(
    mock, varied_mols_years, varied_mols
):
    mock.return_value = varied_mols_years
    mols_with_years = sum(bool(y) for y in varied_mols_years)
    train, valid, test = pubchem_train_valid_test_split(
        varied_mols,
        not_found_behavior="remove",
        train_size=0.6,
        valid_size=0.2,
        test_size=0.2,
    )

    assert_equal(len(train) + len(valid) + len(test), mols_with_years)
    assert_equal(len(train), 6)
    assert_equal(len(valid), 2)
    assert_equal(len(test), 1)


@patch("skfp.model_selection.splitters.pubchem_split._get_pubchem_years")
def test_pubchem_train_test_split_with_additional_data(
    mock, varied_mols_years, varied_mols
):
    mock.return_value = varied_mols_years
    labels = np.ones(len(varied_mols))
    train_mols, test_mols, train_labels, test_labels = pubchem_train_test_split(
        varied_mols, labels
    )

    assert_equal(len(train_mols), len(train_labels))
    assert_equal(len(test_mols), len(test_labels))


@patch("skfp.model_selection.splitters.pubchem_split._get_pubchem_years")
def test_pubchem_train_valid_test_split_with_additional_data(
    mock, varied_mols_years, varied_mols
):
    mock.return_value = varied_mols_years
    labels = np.ones(len(varied_mols))
    train, valid, test, y_train, y_valid, y_test = pubchem_train_valid_test_split(
        varied_mols, labels
    )

    assert_equal(len(train), len(y_train))
    assert_equal(len(valid), len(y_valid))
    assert_equal(len(test), len(y_test))
