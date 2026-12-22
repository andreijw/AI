"""scripts/worktree_venv.sh finds a venv's interpreter and compares paths on every platform.

The script's functions are sourced through a real bash (Git Bash on Windows, found from git's own
install: ``bash`` on Windows' PATH is usually System32's WSL launcher, which this repository never
runs). The end-to-end run, which makes a venv, is TESTING.md's ``ENV-10``.
"""

from __future__ import annotations

import shutil
import subprocess  # nosec B404
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "worktree_venv.sh"


def _bash() -> str | None:
    """A bash that runs this script: Git Bash on Windows, the system's elsewhere."""
    if sys.platform != "win32":
        return shutil.which("bash")
    git = shutil.which("git")
    if git is None:
        return None
    # git.exe sits in <Git>\cmd (or <Git>\bin, <Git>\mingw64\bin); bash.exe in <Git>\bin.
    for root in Path(git).resolve().parents:
        candidate = root / "bin" / "bash.exe"
        if candidate.is_file():
            return str(candidate)
    return None


BASH = _bash()
pytestmark = pytest.mark.skipif(BASH is None, reason="no bash (Git Bash on Windows) found")


def _call(function: str, *args: str, uname: str | None = None) -> str:
    """Source the script without running it, call one of its functions, return its output.

    With ``uname``, a fake ``uname`` printing it comes first on PATH: the script then takes this
    machine for that platform.
    """
    script = SCRIPT.as_posix()
    quoted = " ".join(f"'{a}'" for a in args)
    fake = f"uname() {{ echo '{uname}'; }}; " if uname else ""
    result = subprocess.run(  # nosec B603
        [str(BASH), "-c", f"source '{script}' && {fake}{function} {quoted}"],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def _fake_venv(root: Path, windows_layout: bool) -> Path:
    interpreter = root / ("Scripts/python.exe" if windows_layout else "bin/python")
    interpreter.parent.mkdir(parents=True)
    interpreter.write_text("")
    interpreter.chmod(0o755)
    return interpreter


@pytest.mark.parametrize("windows_layout", [False, True], ids=["bin", "Scripts"])
def test_venv_python_finds_the_interpreter_in_either_layout(tmp_path: Path, windows_layout: bool):
    _fake_venv(tmp_path / "venv", windows_layout)

    found = _call("venv_python", (tmp_path / "venv").as_posix())

    expected = "Scripts/python.exe" if windows_layout else "bin/python"
    assert found.endswith(f"/venv/{expected}"), found


@pytest.mark.parametrize(
    ("windows_layout", "other_platform"), [(False, "MINGW64_NT-10.0"), (True, "Linux")]
)
def test_an_existing_venvs_layout_wins_over_the_platforms(
    tmp_path: Path, windows_layout: bool, other_platform: str
):
    _fake_venv(tmp_path / "venv", windows_layout)

    found = _call("venv_python", (tmp_path / "venv").as_posix(), uname=other_platform)

    expected = "Scripts/python.exe" if windows_layout else "bin/python"
    assert found.endswith(f"/venv/{expected}"), found


@pytest.mark.parametrize(
    ("platform", "expected"),
    [("Linux", "bin/python"), ("Darwin", "bin/python"), ("MINGW64_NT-10.0", "Scripts/python.exe")],
)
def test_venv_python_of_a_missing_venv_names_the_platforms_layout(
    tmp_path: Path, platform: str, expected: str
):
    found = _call("venv_python", (tmp_path / "none").as_posix(), uname=platform)

    assert found.endswith(f"/none/{expected}"), found


def test_venv_python_of_a_missing_venv_names_this_platforms_layout(tmp_path: Path):
    found = _call("venv_python", (tmp_path / "none").as_posix())

    expected = "Scripts/python.exe" if sys.platform == "win32" else "bin/python"
    assert found.endswith(f"/none/{expected}"), found


def test_canonical_dir_prints_the_form_git_worktree_list_prints(tmp_path: Path):
    """Git prints worktrees as C:/x on Windows, where bash's pwd says /c/x: the script compares them."""
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)  # nosec B603, B607
    listed = subprocess.run(  # nosec B603, B607
        ["git", "-C", str(repo), "worktree", "list", "--porcelain"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    git_form = next(
        line.removeprefix("worktree ") for line in listed if line.startswith("worktree ")
    )

    # The native form (C:\... on Windows), the form git prints, and a path with a trailing ..
    for given in (str(repo), git_form, f"{git_form}/sub/.."):
        if given.endswith(".."):
            (repo / "sub").mkdir(exist_ok=True)
        assert _call("canonical_dir", given) == git_form, given


def test_sourcing_the_script_runs_nothing(tmp_path: Path):
    """Sourced for its functions, the script makes no venv and prints nothing."""
    assert _call("true") == ""
