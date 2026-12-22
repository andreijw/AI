"""The test-crafter's mutation runner (.claude/skills/test-crafter/scripts/mutation_check.py): how it
applies a mutation to a file's bytes."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / ".claude"
    / "skills"
    / "test-crafter"
    / "scripts"
    / "mutation_check.py"
)


@pytest.fixture(scope="module")
def mutation_check():
    spec = importlib.util.spec_from_file_location("mutation_check", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


OLD = "    while left:\n        wait()"
NEW = "    wait()"


@pytest.mark.parametrize("newline", ["\n", "\r\n"], ids=["lf", "crlf"])
def test_a_mutation_over_several_lines_applies_whatever_the_line_endings(mutation_check, newline):
    """Its 'old' is written with "\\n", as the check that it occurs once reads the file. A file
    checked out with CRLF (Windows) was left unchanged, so every mutation in it "survived"."""
    source = "def f():\n" + OLD + "\n    return 1\n"
    original = source.replace("\n", newline).encode("utf-8")
    mutated = mutation_check.mutated(original, OLD, NEW)
    assert mutated == ("def f():\n" + NEW + "\n    return 1\n").replace("\n", newline).encode()
