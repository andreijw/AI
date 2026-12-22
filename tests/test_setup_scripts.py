"""setup.sh and setup.ps1 build the same development environment (the maintainer's decision, 2026-12-22).

Both install the five distributions with the same extras, so a test that runs on Linux also runs on
Windows. Two differences are deliberate: the voice extra (Vosk) only on Linux, where its microphone
backend is, and on Windows Box2D only where the MSVC C++ build tools are installed.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SETUP_SH = (REPO_ROOT / "setup.sh").read_text(encoding="utf-8")
SETUP_PS1 = (REPO_ROOT / "setup.ps1").read_text(encoding="utf-8")

# ./packages/<dist>[<extras>], the extras written out or as one variable ($name, ${name}).
_EDITABLE = re.compile(r"\./packages/([\w-]+)\[([^\]]+)\]")
# The first assignment of each variable: name="..." (bash) or $Name = "..." (PowerShell).
_ASSIGNMENT = re.compile(
    r'^\s*(?:[\w-]+\)\s*)?(?:venv="[^"]*";\s*)?\$?(\w+)\s*=\s*"([^"$]*)"', re.MULTILINE
)


def _variables(text: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for name, value in _ASSIGNMENT.findall(text):
        values.setdefault(name, value)
    return values


def _extras(text: str) -> dict[str, set[str]]:
    """Each distribution's extras as the script installs them by default (cpu profile, not Linux)."""
    values = _variables(text)
    found: dict[str, set[str]] = {}
    for dist, spec in _EDITABLE.findall(text):
        name = spec.strip("${}")
        written = values[name] if spec.startswith("$") else spec
        found.setdefault(dist, set()).update(written.split(","))
    return found


def test_setup_scripts_install_the_same_extras():
    expected = {
        "rl-core": {"video", "onnx", "plot"},
        "rl-navigation": {"gym", "challenge", "video"},
        "rl-challenges": {"box2d", "mujoco", "toy-text"},
        "rl-hardware": {"virtual"},
    }

    assert _extras(SETUP_SH) == expected
    assert _extras(SETUP_PS1) == expected


def test_only_setup_sh_adds_the_voice_extra_and_only_on_linux():
    assert 'if [[ "$(uname -s)" == "Linux" ]]; then hardware_extras="virtual,voice"; fi' in SETUP_SH
    assert "voice" not in _variables(SETUP_PS1).get("HardwareExtras", "")


def _function(text: str, name: str) -> str:
    """The body of a PowerShell function, up to the next top-level function or statement."""
    match = re.search(rf"^function {name}\b.*?^\}}", text, re.MULTILINE | re.DOTALL)
    assert match, f"setup.ps1 defines no function {name}"
    return match.group(0)


def test_setup_ps1_builds_box2d_before_installing_the_extras():
    body = _function(SETUP_PS1, "Initialize-Venv")

    build = body.index("Install-Box2D")
    extras = body.index("./packages/rl-challenges[")
    assert build < extras


def test_setup_ps1_drops_box2d_only_when_vswhere_finds_no_cpp_toolset():
    """A build that fails with the compiler present is a real error (lock, network): setup fails."""
    install = _function(SETUP_PS1, "Install-Box2D")
    initialize = _function(SETUP_PS1, "Initialize-Venv")

    toolset = _function(SETUP_PS1, "Test-CppToolset")

    assert "vswhere" in toolset and "Microsoft.VisualStudio.Component.VC.Tools.x86.x64" in toolset
    # The toolset check decides "no-toolset"; a failed build with it is "failed".
    assert re.search(r'if \(-not \(Test-CppToolset\)\)\s*\{[^}]*return "no-toolset"', install)
    assert re.search(r'return "failed"', install)
    assert re.search(r'"failed"\s*\)\s*\{[^}]*return \$false', initialize)
    no_toolset = initialize[initialize.index('-eq "no-toolset"') :]
    assert re.match(
        r'-eq "no-toolset"\)\s*\{\s*\$ChallengeExtras = \(\$ChallengeExtras -split ","'
        r' \| Where-Object \{ \$_ -ne "box2d" \}\) -join ","',
        no_toolset,
    )


def test_setup_ps1_writes_its_extras_once():
    """The fallback drops box2d from the one list, so a new extra cannot be lost without Box2D."""
    assert len(re.findall(r'\$ChallengeExtras = "', SETUP_PS1)) == 1
    assert "mujoco,toy-text" not in SETUP_PS1.replace('"box2d,mujoco,toy-text"', "")


def test_setup_ps1_reports_a_failed_build_tools_install_apart_from_a_failed_build():
    """Without network or lock, installing swig, setuptools and wheel fails before any toolset check."""
    install = _function(SETUP_PS1, "Install-Box2D")
    initialize = _function(SETUP_PS1, "Initialize-Venv")

    tools = install[: install.index("Test-CppToolset")]
    assert 'return "tools-failed"' in tools and 'return "failed"' not in tools
    assert re.search(
        r'"tools-failed"\s*\)\s*\{[^}]*swig, setuptools and wheel[^}]*return \$false', initialize
    )


def test_setup_ps1_restores_path_after_the_box2d_build():
    install = _function(SETUP_PS1, "Install-Box2D")

    assert re.search(
        r"try\s*\{.*\$env:PATH = .*\}\s*finally\s*\{\s*\$env:PATH = \$savedPath", install, re.DOTALL
    )


def test_setup_ps1_repeats_a_missing_box2d_in_its_summary():
    summary = SETUP_PS1[SETUP_PS1.index('Show-Banner "SETUP SUMMARY"') :]

    assert re.search(r'if \(\$Box2DMissing\)\s*\{\s*Write-Host "  \[WARN\] Box2D', summary)
