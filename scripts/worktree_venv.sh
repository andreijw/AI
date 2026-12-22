#!/usr/bin/env bash
# Give a git worktree its own virtual environment, layered on the main checkout's.
#
# The main checkout's environment (.venv, or .venv-gpu with --base .venv-gpu) holds an editable install
# of the main checkout, so a worktree that used it would import the main checkout's code and read its
# challenge entry points. This makes <worktree>/<base>: a venv whose site-packages sees the main
# environment's packages (one .pth line; the main checkout's own editable .pth is not processed from
# there, so its code stays off the path) and holds an editable install of the worktree itself. No
# network: the install uses --no-deps --no-index and the main environment's setuptools.
#
# Usage: scripts/worktree_venv.sh [<worktree>] [--base .venv|.venv-gpu]
# Then run every tool as <worktree>/<base>/bin/python -m ... (on Windows, from Git Bash:
# <worktree>/<base>/Scripts/python.exe). Never `pip install -e` a worktree into the main checkout's
# environment: that redirects every other agent's imports to the worktree.

# The interpreter of the venv at $1: Scripts/python.exe in a Windows venv, bin/python elsewhere. For a
# venv not made yet, the layout this platform's venv will have.
venv_python() {
    if [[ -f "$1/Scripts/python.exe" ]]; then
        echo "$1/Scripts/python.exe"
    elif [[ -e "$1/bin/python" ]]; then
        echo "$1/bin/python"
    elif [[ "$(uname -s)" == MINGW* || "$(uname -s)" == MSYS* || "$(uname -s)" == CYGWIN* ]]; then
        echo "$1/Scripts/python.exe"
    else
        echo "$1/bin/python"
    fi
}

# The directory $1 as `git worktree list` prints it: C:/x on Windows (where bash's pwd says /c/x).
canonical_dir() {
    (cd "$1" && { pwd -W 2>/dev/null || pwd; })
}

# A Python's purelib directory, with forward slashes (bash globs read a backslash as an escape).
purelib() {
    "$1" -c 'import sysconfig; print(sysconfig.get_path("purelib").replace("\\", "/"))'
}

main() {
    local worktree="" base=".venv"
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --base)
                [[ $# -ge 2 ]] || { echo "--base needs a value (.venv or .venv-gpu)" >&2; exit 2; }
                base="$2"; shift 2 ;;
            -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
            *) worktree="$1"; shift ;;
        esac
    done
    worktree="$(canonical_dir "${worktree:-$(dirname "$0")/..}")"
    # The first entry of `git worktree list` is the main checkout.
    local main
    main="$(git -C "$worktree" worktree list --porcelain | sed -n '1s/^worktree //p')"
    if [[ "$main" == "$worktree" ]]; then
        echo "$worktree is the main checkout: use its own $base (./setup.sh, or .\\setup.ps1 on Windows)." >&2
        exit 2
    fi
    local main_python
    main_python="$(venv_python "$main/$base")"
    [[ -x "$main_python" ]] || {
        echo "No $main_python: run ./setup.sh (.\\setup.ps1 on Windows) in $main first." >&2
        exit 2
    }

    "$main_python" -m venv "$worktree/$base"
    local python main_site site
    python="$(venv_python "$worktree/$base")"
    main_site="$(purelib "$main_python")"
    site="$(purelib "$python")"
    echo "$main_site" > "$site/_main_checkout.pth"

    local projects=("$worktree")
    if [[ -d "$worktree/packages" ]]; then
        # Only when this re-runs into a venv made before the split into packages/: it holds the old single
        # distribution, whose .pth points at src/. A fresh venv never has it.
        if compgen -G "$site/rl_cartpole-*.dist-info" > /dev/null; then
            "$python" -m pip uninstall --quiet -y rl-cartpole
        fi
        projects=()
        local pyproject
        for pyproject in "$worktree"/packages/*/pyproject.toml; do
            projects+=("$(dirname "$pyproject")")
        done
    fi
    # The editable install builds with the main environment's setuptools (no network); setup.sh and setup.ps1
    # install it with Box2D's build tools.
    "$python" -c "import setuptools" 2>/dev/null || {
        echo "$main/$base has no setuptools: rerun ./setup.sh (.\\setup.ps1 -Update on Windows) in $main." >&2
        exit 2
    }
    local editables=() project
    for project in "${projects[@]}"; do
        editables+=(-e "$project")
    done
    "$python" -m pip install --quiet --no-deps --no-index --no-build-isolation "${editables[@]}"
    "$python" -c "import rl_core; print('rl_core from', rl_core.__file__)"
    echo "Ready: run tools as $python -m ..."
}

# Run only when executed; sourced (by tests/test_worktree_venv.py), it only defines the functions.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    set -euo pipefail
    main "$@"
fi
