"""compare_explorer.py: the exploration comparison's command line. It writes only where it is
told, refuses to overwrite records, and reports only records of one run of known code.

Every run here plays tuning layouts (12000 to 12199) for a few steps; 80000 to 80499 are the
judged layouts and are played once, by the judged run only.
"""

import json
import os

import pytest

from rl_navigation.exploration_comparison import load_records
from tests.helpers import run_main

FIRST = 12000  # tuning layouts
QUICK = ["--first-seed", str(FIRST), "--episodes", "1", "--max-steps", "5"]


def _files(root):
    return sorted(
        os.path.relpath(os.path.join(d, f), root) for d, _, files in os.walk(root) for f in files
    )


def test_without_output_paths_it_prints_and_writes_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    run_main([*QUICK, "--rows", "E-oracle"], monkeypatch, module="compare_explorer")
    assert "| E-oracle | 1 |" in capsys.readouterr().out
    assert _files(tmp_path) == []


def test_it_writes_the_records_and_the_report_where_told(tmp_path, monkeypatch):
    records, report = tmp_path / "out" / "records.json", tmp_path / "out" / "report.md"
    run_main(
        [*QUICK, "--rows", "E-oracle", "E-truepose", "--records", str(records)],
        monkeypatch,
        module="compare_explorer",
    )
    rows, header = load_records(records)
    assert [r.name for r in rows] == ["E-oracle", "E-truepose"]
    assert [e.status for r in rows for e in r.episodes] == ["timeout", "timeout"]
    names = dict(header)
    assert names["Seeds"] == f"{FIRST} to {FIRST} (1 layouts)" and "Commit" in names
    assert names["Max steps"] == "5" and "Working tree" in names
    run_main(
        ["--from-records", str(records), "--report", str(report)], monkeypatch, "compare_explorer"
    )
    assert _files(tmp_path) == ["out/records.json", "out/report.md"]
    assert "| E-truepose | 1 |" in report.read_text(encoding="utf-8")


def test_it_refuses_to_overwrite_records(tmp_path, monkeypatch, capsys):
    records = tmp_path / "records.json"
    records.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit):
        run_main(
            [*QUICK, "--rows", "E-oracle", "--records", str(records)],
            monkeypatch,
            module="compare_explorer",
        )
    assert "exists" in capsys.readouterr().err
    assert records.read_text(encoding="utf-8") == "{}"


@pytest.mark.parametrize(
    "key, value", [("Commit", "other"), ("Working tree", "unknown"), ("Max steps", "7")]
)
def test_it_refuses_records_of_other_or_unknown_code(tmp_path, monkeypatch, capsys, key, value):
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    run_main(
        [*QUICK, "--rows", "E-oracle", "--records", str(first)], monkeypatch, "compare_explorer"
    )
    run_main(
        [*QUICK, "--rows", "E-truepose", "--records", str(second)], monkeypatch, "compare_explorer"
    )
    data = json.loads(second.read_text(encoding="utf-8"))
    data["header"] = [[k, value if k == key else v] for k, v in data["header"]]
    second.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(SystemExit):
        run_main(["--from-records", str(first), str(second)], monkeypatch, "compare_explorer")
    assert repr(key) in capsys.readouterr().err


def test_the_header_says_the_hand_built_cases_ignore_the_seeds(tmp_path, monkeypatch):
    edge, both = tmp_path / "edge.json", tmp_path / "both.json"
    run_main([*QUICK, "--rows", "E-edge", "--records", str(edge)], monkeypatch, "compare_explorer")
    cases = "E-edge plays its 12 hand-built cases, whatever the seeds"
    assert dict(load_records(edge)[1])["Seeds"] == f"none: {cases}"
    run_main(
        [*QUICK, "--rows", "E-oracle", "E-edge", "--records", str(both)],
        monkeypatch,
        "compare_explorer",
    )
    assert dict(load_records(both)[1])["Seeds"] == f"{FIRST} to {FIRST} (1 layouts); {cases}"


@pytest.mark.parametrize(
    "args, message",
    [
        (["--from-records", "a.json", "--first-seed", "1"], "plays nothing"),
        (["--rows", "E-oracle"], "--first-seed and --episodes"),
        (["--first-seed", "1", "--episodes", "0", "--rows", "E-oracle"], "positive"),
    ],
)
def test_it_refuses_bad_arguments_before_playing(monkeypatch, capsys, args, message):
    with pytest.raises(SystemExit):
        run_main(args, monkeypatch, module="compare_explorer")
    assert message in capsys.readouterr().err
