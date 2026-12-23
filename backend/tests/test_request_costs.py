"""
What one request costs the server: the health check asks the database nothing, and an uploaded
file of rows is read by the columns it needs, up to a number of rows.
Run from backend/: python -m pytest tests/test_request_costs.py
"""

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tests.test_runs import app  # noqa: E402, F401


@pytest.fixture()
def connections():
    """Every connection taken from a database pool while the test runs, whichever engine it belongs to."""
    from sqlalchemy import event
    from sqlalchemy.pool import Pool

    taken: list = []

    def note(dbapi_connection, record, proxy):
        taken.append(record)

    event.listen(Pool, "checkout", note)
    yield taken
    event.remove(Pool, "checkout", note)


def test_the_health_check_asks_the_database_nothing(app, connections):
    assert app.client.get("/runs").status_code == 200 and connections, "the count sees an ordinary route's connection"
    connections.clear()
    answer = app.client.get("/health")
    assert answer.status_code == 200 and answer.json()["status"] == "healthy"
    assert isinstance(answer.json()["available_models"], list) and not connections


# Uploaded CSV files

# As people write and export them: columns left out of a row, a comma too many in the header, blank lines, other columns, quotes
ORDINARY_FILES = {
    "a group only where a row has one": ("rows.csv", "text,label,group\nthe sky is blue,1\ngrass is red,0,b\nsnow is white,1,a\n"),
    "a comma at the end of the header": ("rows.csv", "text,label,\none,1\ntwo,0\n"),
    "blank lines, other columns, quotes": ("rows.csv", 'id,Text,LABEL ,note\n1,"a, b",yes,x\n\n2,"c ""d""\nnext line",no\n3,e,yes,z,too many\n'),
    "a column twice": ("rows.csv", "text,label,text\nfirst,1,last\nfirst,0,end\nleft out,1\n"),
    "tabs, Windows line ends and a byte order mark": ("rows.tsv", "\ufefftext\tlabel\r\none\t1\r\ntwo\t0\r\n"),
    "pairs": ("pairs.csv", "clean,corrupted,correct,incorrect,group,source\nWhen Mary met John,When Mary met Mary,John,Mary\nOne,Two,a,b,g,web\n"),
}

NEEDED = {"text", "label", "group", "clean", "corrupted", "correct", "incorrect"}


@pytest.mark.parametrize("name", ORDINARY_FILES)
def test_an_ordinary_csv_file_gives_its_needed_columns(name):
    import csv
    import io

    from core.probes.datasets import _read_records

    filename, content = ORDINARY_FILES[name]
    content = content.encode().decode("utf-8-sig")
    records = csv.DictReader(io.StringIO(content), dialect="excel-tab" if filename.endswith(".tsv") else "excel")
    whole = [{(column or "").strip().lower(): value for column, value in record.items()} for record in records]
    assert _read_records(filename, content, NEEDED, "") == [{column: value for column, value in record.items() if column in NEEDED} for record in whole]
    assert len(whole) >= 2


def test_uploaded_rows_and_pairs_take_the_columns_they_need(app):
    def upload(path, name):
        filename, content = ORDINARY_FILES[name]
        return app.client.post(path, files={"file": (filename, content.encode(), "text/csv")})

    assert upload("/probes/datasets/parse", "a group only where a row has one").json()["rows"] == [
        {"text": "the sky is blue", "label": 1, "group": None}, {"text": "grass is red", "label": 0, "group": "b"},
        {"text": "snow is white", "label": 1, "group": "a"},
    ]
    parsed = upload("/attribution/tasks/parse", "pairs").json()
    assert [(row["clean"], row["corrupted"], row["correct"], row["group"]) for row in parsed["rows"]] == [
        ("When Mary met John", "When Mary met Mary", " John", None), ("One", "Two", " a", "g"),
    ]
    refused = upload("/probes/datasets/parse", "pairs")
    assert refused.status_code == 400 and refused.json()["detail"] == 'The file needs "text" and "label" columns'


def test_columns_that_arent_needed_cost_next_to_nothing():
    import time

    from core.probes.datasets import parse_upload

    data = ("text,label" + "".join(f",c{i}" for i in range(3000)) + "\n" + "yes,1\nno,0\n" * 1500).encode()
    started = time.perf_counter()
    assert len(parse_upload("rows.csv", data)["rows"]) == 3000
    assert time.perf_counter() - started < 0.3


@pytest.mark.parametrize("name, header, row", [("rows.csv", "text,label\n", "a,\n"), ("rows.jsonl", "", '{"text": "a"}\n'), ("rows.json", "[", "{},")])
def test_a_file_is_read_up_to_a_number_of_rows(name, header, row):
    from core.attribution.tasks import parse_upload as parse_pairs
    from core.probes.datasets import MAX_UPLOAD_ROWS, DatasetParseError, parse_upload

    data = (header + row * (MAX_UPLOAD_ROWS + 1)).encode()
    data = data[:-1] + b"]" if name.endswith(".json") else data
    for parse, limit in ((parse_upload, "a dataset can have at most 2,000"), (parse_pairs, "a run takes at most 200 pairs")):
        with pytest.raises(DatasetParseError, match=f"The file has over 100,000 rows; {limit}"):
            parse(name, data)


@pytest.mark.parametrize("name", ["rows.json", "rows.jsonl"])
def test_a_json_field_is_a_text_or_a_number(name):
    from core.attribution.tasks import parse_upload as parse_pairs
    from core.probes.datasets import DatasetParseError, parse_upload

    def data(*records) -> bytes:
        return (json.dumps(records) if name == "rows.json" else "\n".join(map(json.dumps, records))).encode()

    # Other fields may hold anything (the other kind of file's too), and labels be numbers or true and false
    parsed = parse_upload(name, data({"Text": "a", "label": True, "tags": [["x"]]}, {"text": 7, "label": False, "correct": ["b"]}))
    assert [(row["text"], row["label"]) for row in parsed["rows"]] == [("a", 1), ("7", 0)]
    row, pair = {"text": "a", "label": 1}, {"clean": "One two", "corrupted": "Two one"}
    assert len(parse_pairs(name, data({**pair, "text": [1]}))["rows"]) == 1
    for parse, whole, field in ((parse_upload, row, {"text": ["a"]}), (parse_upload, row, {"label": {"is": 1}}), (parse_pairs, pair, {"group": [["g"]]})):
        with pytest.raises(DatasetParseError, match=f"Record 2's \"{[*field][0]}\" is a list or an object; it has to be a text or a number"):
            parse(name, data(whole, {**whole, **field}))


def test_a_spreadsheets_empty_rows_dont_count():
    from core.probes.datasets import MAX_UPLOAD_ROWS, parse_upload

    parsed = parse_upload("rows.csv", b"text,label,note\na,1,\n" + b",,\n" * (MAX_UPLOAD_ROWS + 1) + b"\nb,0,x\n,,y\n")
    assert [row["text"] for row in parsed["rows"]] == ["a", "b"]
    assert parsed["warnings"] == [f"Skipped {MAX_UPLOAD_ROWS + 2} row(s) with no text or label"]
