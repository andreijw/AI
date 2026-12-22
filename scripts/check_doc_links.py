#!/usr/bin/env python3
"""Check that every relative link in the repository's Markdown resolves.

A link counts when its target is a file or folder (resolved from the folder of the file that holds
it) and, if it carries an anchor into a Markdown file, when that file has a heading with the
GitHub slug. Fenced code, inline code and URLs (``http:``, ``https:``, ``mailto:``) are skipped.

One exception: a missing target inside ``plots/``, ``logs/``, ``checkpoints/`` or ``videos/`` passes
when git ignores it, since those folders hold generated output (a benchmark report links its plot)
that a fresh clone does not have. A typo in a link into one of them therefore passes too.

CI runs this on every pull request, docs-only ones included, with the runner's own ``python3``, so
keep it stdlib-only.

``--python-blocks`` checks something else: it runs Ruff on every fenced ``python``, ``py`` and
``python3`` block (``ruff`` on PATH or installed for this interpreter; exit 2 when it is neither). A
snippet is a fragment, so the rules that need the rest of a program are off (``BLOCK_IGNORES``);
a block that cannot pass alone is tagged ``text`` or follows ``<!-- check-doc-python: skip -->``
(on the line before the fence, or before one blank line, which markdownlint's MD031 asks for).
"""

from __future__ import annotations

import importlib.util
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import NamedTuple
from urllib.parse import unquote

REPO_ROOT = Path(__file__).resolve().parents[1]
SKIPPED_DIRS = {".git", "node_modules", "__pycache__"}
GENERATED_DIRS = {"plots", "logs", "checkpoints", "videos"}
PYTHON_TAGS = {"python", "py", "python3"}
SKIP_MARKER = "<!-- check-doc-python: skip -->"
# Default-deny: a code is listed only with a block in the docs (or in the tests) that needs it.
BLOCK_IGNORES = {
    "F821": "a snippet uses names defined elsewhere",
    "F401": "a snippet shows an import without using it",
    "I001": "import order and layout are the formatter's job",
    "B018": "a bare value stands for the output of the line before",
    "B007": "a loop shows `for episode in ...` without using the counter",
}

FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
INLINE_CODE = re.compile(r"(`+)(?:(?!\1).)+?\1", re.DOTALL)
LINK = re.compile(
    r"\]\(\s*(<[^>]*>|[^()\s]*(?:\([^()\s]*\)[^()\s]*)*)(?:\s+(?:\"[^\"]*\"|'[^']*'))?\s*\)"
)
HEADING = re.compile(r"^ {0,3}#{1,6}[ \t]+(.*?)(?:[ \t]+#+)?[ \t]*$")
HTML_ANCHOR = re.compile(r"""<a\s[^>]*?(?:id|name)=["']([^"']+)["']""", re.IGNORECASE)
URL_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")


def markdown_files(root: Path) -> list[Path]:
    """Tracked and not-yet-tracked (but not ignored) Markdown files; a walk when git is absent."""
    try:
        listed = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z", "*.md"],
            cwd=root,
            capture_output=True,
            check=True,
        ).stdout.decode("utf-8")
        names = [name for name in listed.split("\0") if name]
        return sorted(root / name for name in names if (root / name).is_file())
    except (OSError, subprocess.CalledProcessError):
        return sorted(
            path
            for path in root.rglob("*.md")
            if not SKIPPED_DIRS & set(path.relative_to(root).parts)
        )


def _blank(match: re.Match[str]) -> str:
    """The same text with every character but newlines replaced, so line numbers survive."""
    return re.sub(r"[^\n]", " ", match.group(0))


class Block(NamedTuple):
    """A fenced code block: its info word, Markdown lines (1-based) and body text."""

    info: str
    first_line: int  # the line of the first body line
    end_line: int  # the closing fence, or the last line when the fence never closes
    body: str
    skip: bool  # the line before the opening fence is SKIP_MARKER


def fenced_blocks(text: str) -> list[Block]:
    """Every fenced code block of ``text``; the one place that knows the fence rules."""
    blocks: list[Block] = []
    lines = text.split("\n")
    fence: str | None = None
    info, start, skip = "", 0, False
    for number, line in enumerate(lines, start=1):
        opener = FENCE.match(line)
        if fence is None:
            if opener:
                fence = opener.group(1)[0] * len(opener.group(1))
                rest = line[opener.end() :].split()
                info = rest[0].lower() if rest else ""
                start = number
                skip = _marked_skip(lines, number)
            continue
        stripped = line.strip()
        closes = opener and stripped == fence[0] * len(stripped) and len(stripped) >= len(fence)
        if closes:
            blocks.append(_block(lines, info, start, number, skip, closed=True))
            fence = None
    if fence is not None:
        blocks.append(_block(lines, info, start, len(lines), skip, closed=False))
    return blocks


def _marked_skip(lines: list[str], fence_line: int) -> bool:
    """True when SKIP_MARKER is the line before the fence, or before one blank line (MD031)."""
    before = [line.strip() for line in lines[max(fence_line - 3, 0) : fence_line - 1]]
    return SKIP_MARKER in before[-1:] or before[-2:] == [SKIP_MARKER, ""]


def _block(lines: list[str], info: str, start: int, end: int, skip: bool, closed: bool) -> Block:
    body = "\n".join(line.rstrip("\r") for line in lines[start : end - 1 if closed else end])
    return Block(info, start + 1, end, body, skip)


def outside_fences(text: str) -> str:
    """``text`` with fenced code blocks blanked out (line numbers kept)."""
    lines = text.split("\n")
    for block in fenced_blocks(text):
        for number in range(block.first_line - 1, block.end_line + 1):
            lines[number - 1] = ""
    return "\n".join(lines)


def prose(text: str) -> str:
    """``text`` with fenced code and inline code blanked out."""
    return INLINE_CODE.sub(_blank, outside_fences(text))


def slug(heading: str) -> str:
    """GitHub's anchor for a heading's text: lower case, markup and punctuation dropped."""
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", heading)  # a link keeps its text
    text = re.sub(r"<[^>]+>", "", text)
    text = text.replace("`", "").replace("*", "")
    text = re.sub(r"(?<!\w)_|_(?!\w)", "", text)  # emphasis underscores, not snake_case
    text = text.strip().lower()
    return re.sub(r"[^\w\- ]", "", text).replace(" ", "-")


def anchors(text: str) -> set[str]:
    """Every anchor a Markdown file offers: its heading slugs (repeats get -1, -2) and HTML ids."""
    found: set[str] = set()
    seen: dict[str, int] = {}
    for line in outside_fences(text).split("\n"):
        match = HEADING.match(line)
        if match:
            base = slug(match.group(1))
            count = seen.get(base, 0)
            seen[base] = count + 1
            found.add(base if count == 0 else f"{base}-{count}")
    found.update(HTML_ANCHOR.findall(text))
    return found


def _git_ignored_output(root: Path, path: Path) -> bool:
    """True for a path inside a generated-output folder that git ignores (a link to a plot)."""
    try:
        relative = path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    if not relative.parts or relative.parts[0] not in GENERATED_DIRS:
        return False
    try:
        done = subprocess.run(
            ["git", "check-ignore", "-q", "--no-index", str(relative)],
            cwd=root,
            capture_output=True,
            check=False,
        )
    except OSError:
        return False
    return done.returncode == 0


def check_links(root: Path) -> tuple[list[str], int]:
    """Broken links under ``root`` as ``file:line: message`` strings, and how many were checked."""
    texts = {path: path.read_text(encoding="utf-8") for path in markdown_files(root)}
    anchor_cache: dict[Path, set[str]] = {}

    def anchors_of(path: Path) -> set[str]:
        if path not in anchor_cache:
            anchor_cache[path] = {a.lower() for a in anchors(path.read_text(encoding="utf-8"))}
        return anchor_cache[path]

    problems: list[str] = []
    checked = 0
    for path, text in texts.items():
        where = path.relative_to(root).as_posix()
        body = prose(text)
        for match in LINK.finditer(body):
            target = match.group(1).strip("<>")
            if not target or URL_SCHEME.match(target):
                continue
            checked += 1
            line = body.count("\n", 0, match.start()) + 1
            file_part, _, anchor = target.partition("#")
            file_part, anchor = unquote(file_part), unquote(anchor)
            if file_part.startswith("/"):
                destination = root / file_part.lstrip("/")
            else:
                destination = path.parent / file_part if file_part else path
            if file_part and not destination.exists():
                if not _git_ignored_output(root, destination):
                    problems.append(f"{where}:{line}: no such file or folder: {target}")
                continue
            is_markdown = destination.is_file() and destination.suffix.lower() == ".md"
            if anchor and is_markdown and anchor.lower() not in anchors_of(destination):
                problems.append(f"{where}:{line}: no heading for the anchor: {target}")
    return problems, checked


def find_ruff() -> list[str] | None:
    """The command that starts Ruff: ``ruff`` on PATH, else the running interpreter's module."""
    found = shutil.which("ruff")
    if found:
        return [found]
    return [sys.executable, "-m", "ruff"] if importlib.util.find_spec("ruff") else None


def python_block_findings(root: Path) -> list[str]:
    """Ruff findings in the Python blocks of ``root``'s Markdown, as ``file:line: message``.

    Ruff runs from ``root`` (its ``[tool.ruff]`` applies) on each block through stdin under the
    name ``<file>.py``, which sits outside every ``per-file-ignores`` glob. A syntax error is a
    finding. Raises ``FileNotFoundError`` when Ruff is not installed.
    """
    ruff = find_ruff()
    if ruff is None:
        raise FileNotFoundError("ruff")
    findings: list[str] = []
    for path in markdown_files(root):
        where = path.relative_to(root).as_posix()
        text = path.read_text(encoding="utf-8")
        for block in fenced_blocks(text):
            if block.info not in PYTHON_TAGS or block.skip:
                continue
            done = subprocess.run(  # nosec B603
                [
                    *ruff,
                    "check",
                    "--no-cache",
                    "--output-format=concise",
                    "--extend-ignore",
                    ",".join(BLOCK_IGNORES),
                    "--stdin-filename",
                    f"{where}.py",
                    "-",
                ],
                cwd=root,
                input=textwrap.dedent(block.body) + "\n",
                capture_output=True,
                text=True,
                check=False,
            )
            # Ruff names the file with the platform's separator: "docs\page.md.py" on Windows.
            named = re.escape(where).replace("/", r"[/\\]")
            for line in done.stdout.splitlines():
                match = re.match(rf"{named}\.py:(\d+):(\d+): (.*)", line)
                if match:
                    number = block.first_line + int(match.group(1)) - 1
                    findings.append(f"{where}:{number}: {match.group(3)}")
            if done.returncode not in (0, 1):
                findings.append(f"{where}:{block.first_line}: ruff failed: {done.stderr.strip()}")
    return findings


def main(argv: list[str] | None = None) -> int:
    if "--python-blocks" in (sys.argv[1:] if argv is None else argv):
        try:
            findings = python_block_findings(REPO_ROOT)
        except FileNotFoundError:
            print("ruff is not installed: cannot check the Python blocks.", file=sys.stderr)
            return 2
        for finding in findings:
            print(finding)
        print(f"{len(findings)} findings in Python blocks.")
        return 1 if findings else 0
    problems, checked = check_links(REPO_ROOT)
    for problem in problems:
        print(problem)
    print(f"{len(problems)} broken links over {checked} checked.")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
