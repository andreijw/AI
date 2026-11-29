"""Every relative link, cross-file anchor and file path in the repository's Markdown resolves."""

import os
import subprocess
from pathlib import Path

import pytest

from tests.helpers import load_script

check_doc_links = load_script("check_doc_links")

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write(root: Path, name: str, text: str) -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _problems(root: Path) -> list[str]:
    return check_doc_links.check_links(root)[0]


def test_the_repository_has_no_broken_link():
    problems, checked = check_doc_links.check_links(REPO_ROOT)
    assert checked > 50, f"only {checked} links found: the scan lost the Markdown files"
    assert problems == [], "broken links:\n" + "\n".join(problems)


def test_a_link_to_a_missing_file_is_reported_with_its_file_and_line(tmp_path):
    _write(tmp_path, "README.md", "# Title\n\nSee [the guide](docs/guide.md).\n")
    problems = _problems(tmp_path)
    assert len(problems) == 1, f"expected one broken link, got {problems}"
    assert "README.md:3" in problems[0] and "docs/guide.md" in problems[0]


def test_a_link_to_an_existing_file_or_folder_passes(tmp_path):
    _write(tmp_path, "docs/guide.md", "# Guide\n")
    _write(tmp_path, "README.md", "[g](docs/guide.md) and [d](docs/)\n")
    assert _problems(tmp_path) == []


def test_a_path_resolves_from_the_folder_of_the_file_that_holds_it(tmp_path):
    _write(tmp_path, "README.md", "# Top\n")
    _write(tmp_path, "docs/guide.md", "[up](../README.md) [wrong](docs/guide.md)\n")
    problems = _problems(tmp_path)
    assert len(problems) == 1, (
        f"only the link written from the repository root should fail: {problems}"
    )
    assert problems[0].startswith("docs/guide.md:1:"), problems[0]
    assert problems[0].endswith("no such file or folder: docs/guide.md"), problems[0]


def test_a_cross_file_anchor_must_match_a_heading_by_github_slug_rules(tmp_path):
    _write(
        tmp_path,
        "docs/guide.md",
        "# Guide\n\n## AI Assistant Skills\n\n## `Foo` (bar, baz)\n\n## Same\n\n## Same\n",
    )
    _write(
        tmp_path,
        "README.md",
        "[a](docs/guide.md#ai-assistant-skills) [b](docs/guide.md#foo-bar-baz) "
        "[c](docs/guide.md#same-1) [d](docs/guide.md#missing)\n",
    )
    problems = _problems(tmp_path)
    assert len(problems) == 1 and "#missing" in problems[0], f"only #missing is wrong: {problems}"


def test_a_same_file_anchor_is_checked_too(tmp_path):
    _write(tmp_path, "README.md", "# Top\n\n[ok](#top) [bad](#nowhere)\n")
    problems = _problems(tmp_path)
    assert len(problems) == 1 and "#nowhere" in problems[0], f"got {problems}"


def test_code_and_urls_are_not_checked(tmp_path):
    _write(
        tmp_path,
        "README.md",
        "# Top\n\n```\n[x](missing.md)\n```\n\nInline `[y](missing.md)` and "
        "[z](https://example.com/missing.md) and [m](mailto:a@b.c).\n",
    )
    assert _problems(tmp_path) == []


def test_non_ascii_headings_and_files_are_read_as_utf_8(tmp_path):
    _write(tmp_path, "docs/guide.md", "## Résumé → what's next\n")
    _write(tmp_path, "README.md", "[r](docs/guide.md#résumé--whats-next)\n")
    assert _problems(tmp_path) == []


def _git_repo(root: Path, ignore: str) -> None:
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    (root / ".gitignore").write_text(ignore, encoding="utf-8")


def test_a_missing_file_in_an_ignored_output_folder_passes(tmp_path):
    _git_repo(tmp_path, "plots/\n")
    _write(tmp_path, "README.md", "![plot](plots/x.png)\n")
    assert _problems(tmp_path) == [], "a generated plot is absent from a fresh clone, not broken"


def test_a_missing_tracked_path_is_still_reported_in_a_git_repo(tmp_path):
    _git_repo(tmp_path, "plots/\n")
    _write(tmp_path, "README.md", "[a](docs/missing.md) [b](other/x.png)\n")
    problems = _problems(tmp_path)
    assert len(problems) == 2, f"neither path is an ignored output folder: {problems}"


def test_an_ignored_path_outside_the_output_folders_is_still_reported(tmp_path):
    _git_repo(tmp_path, "build/\n")
    _write(tmp_path, "README.md", "[a](build/x.png)\n")
    assert len(_problems(tmp_path)) == 1, "only plots, logs, checkpoints and videos are exempt"


# ---------------------------------------------------------------- fenced_blocks


def _blocks(text: str):
    return check_doc_links.fenced_blocks(text)


def test_fenced_blocks_reports_info_first_body_line_and_body():
    found = _blocks("# T\n\n```python\nx = 1\ny = 2\n```\n\nafter\n")
    assert len(found) == 1
    assert found[0].info == "python"
    assert found[0].first_line == 4
    assert found[0].body == "x = 1\ny = 2"


def test_fenced_blocks_info_is_lower_cased_and_first_word_only():
    infos = [
        b.info for b in _blocks("```Python\na\n```\n```python title=x  \nb\n```\n```\nc\n```\n")
    ]
    assert infos == ["python", "python", ""]


def test_fenced_blocks_reads_tilde_fences_and_up_to_three_leading_spaces():
    text = "~~~py\na = 1\n~~~\n\n   ```python\nb = 2\n   ```\n\n    ```python\nc = 3\n    ```\n"
    assert [b.body for b in _blocks(text)] == ["a = 1", "b = 2"]  # four spaces: not a fence


def test_fenced_blocks_keeps_an_unclosed_fence_to_the_end_of_the_file():
    found = _blocks("```python\nx = 1\ny = 2\n")
    assert found[0].body.startswith("x = 1\ny = 2")
    assert found[0].first_line == 2


def test_fenced_blocks_survive_crlf_line_endings():
    found = _blocks("```python\r\nx = 1\r\n```\r\nafter\r\n")
    assert [b.body for b in found] == ["x = 1"]
    assert found[0].info == "python"


def test_a_longer_closing_fence_is_needed_for_a_longer_opening_fence():
    found = _blocks("````python\n```\nx = 1\n````\n")
    assert [b.body for b in found] == ["```\nx = 1"]


def test_the_skip_marker_marks_only_the_block_on_the_next_line():
    text = (
        "<!-- check-doc-python: skip -->\n```python\na\n```\n\n"
        "<!-- check-doc-python: skip -->\n\n```python\nb\n```\n"
        "<!-- check-doc-python: skip -->\n\n\n```python\nc\n```\n"
        "<!-- check-doc-python: skip -->\ntext\n```python\nd\n```\n```python\ne\n```\n"
    )
    assert [b.skip for b in _blocks(text)] == [True, True, False, False, False]


def test_outside_fences_blanks_every_fenced_line_and_keeps_the_rest():
    text = "a\n```python\ncode\n```\nb\n~~~\nmore\n"
    assert check_doc_links.outside_fences(text) == "a\n\n\n\nb\n\n\n"


# ---------------------------------------------------------------- python_block_findings


def _doc_root(tmp_path: Path, *blocks: str, tag: str = "python") -> Path:
    """A scratch repo with the project's Ruff settings and one doc holding the blocks."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "pyproject.toml").write_bytes((REPO_ROOT / "pyproject.toml").read_bytes())
    body = "# Title\n\n" + "".join(f"```{tag}\n{block}\n```\n\n" for block in blocks)
    _write(tmp_path, "docs/page.md", body)
    return tmp_path


def _findings(root: Path) -> list[str]:
    return check_doc_links.python_block_findings(root)


def test_a_clean_block_has_no_finding(tmp_path):
    assert _findings(_doc_root(tmp_path, "x = 1\nprint(x)")) == []


def test_a_syntax_error_is_reported_at_the_markdown_line(tmp_path):
    found = _findings(_doc_root(tmp_path, "x = 1\ndef broken(:\n    pass"))
    assert found
    assert found[0].startswith("docs/page.md:5:")  # fence on line 3, body from line 4


def test_a_finding_in_a_later_block_is_reported_at_its_own_line(tmp_path):
    found = _findings(_doc_root(tmp_path, "x = 1", 'print(f"no placeholder")'))
    assert len(found) == 1 and found[0].startswith("docs/page.md:8:") and "F541" in found[0]


def test_an_indented_first_line_is_dedented_without_moving_line_numbers(tmp_path):
    found = _findings(_doc_root(tmp_path, '    y = f"plain"\n    z = 2'))
    assert len(found) == 1 and found[0].startswith("docs/page.md:4:") and "F541" in found[0]


@pytest.mark.parametrize(
    "block",
    [
        "print(undefined_name)",  # F821
        "import os",  # F401
        "import sys\nimport os\nprint(sys, os)",  # I001
        "x = 1\nx",  # B018
        "for episode in range(3):\n    print('hi')",  # B007
    ],
)
def test_each_ignored_code_has_a_block_that_passes(tmp_path, block):
    assert _findings(_doc_root(tmp_path, block)) == []


@pytest.mark.parametrize(
    ("block", "code"),
    [
        ('with open("a", "r") as f:\n    f.read()', "UP015"),
        ("import os\nprint(os)\nimport sys\nprint(sys)", "E402"),
        ("def f():\n    pass\n\n\ndef f():\n    pass", "F811"),
    ],
)
def test_a_denied_code_is_reported(tmp_path, block, code):
    found = _findings(_doc_root(tmp_path, block))
    assert any(code in line for line in found), found


def test_a_text_block_is_not_checked(tmp_path):
    assert _findings(_doc_root(tmp_path, "def broken(:", tag="text")) == []


def test_py_and_python3_blocks_are_checked(tmp_path):
    assert _findings(_doc_root(tmp_path, "def broken(:", tag="py"))
    assert _findings(_doc_root(tmp_path, "def broken(:", tag="python3"))


def test_the_skip_marker_silences_exactly_the_next_block(tmp_path):
    root = _doc_root(tmp_path)
    _write(
        root,
        "docs/page.md",
        "<!-- check-doc-python: skip -->\n\n```python\ndef broken(:\n```\n\n"
        "```python\ndef also_broken(:\n```\n",
    )
    found = _findings(root)
    assert found and all(line.startswith("docs/page.md:8:") for line in found[:1])
    assert not any(line.startswith("docs/page.md:4:") for line in found)


def test_a_doc_block_inherits_no_per_file_ignore(tmp_path):
    """tests/* waive N806 for some files; a doc block lies under docs/ and must not."""
    found = _findings(_doc_root(tmp_path, "def f():\n    Matrix = 1\n    return Matrix"))
    assert any("N806" in line for line in found), found


def test_python_block_findings_reads_crlf_files(tmp_path):
    root = _doc_root(tmp_path)
    (root / "docs/page.md").write_bytes(b"```python\r\ndef broken(:\r\n```\r\n")
    assert _findings(root)[0].startswith("docs/page.md:2:")


def test_missing_ruff_exits_2_with_a_message(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(check_doc_links.shutil, "which", lambda *a, **k: None)
    monkeypatch.setattr(check_doc_links.importlib.util, "find_spec", lambda *a, **k: None)
    monkeypatch.setattr(check_doc_links, "REPO_ROOT", _doc_root(tmp_path, "x = 1"))
    assert check_doc_links.main(["--python-blocks"]) == 2
    assert "ruff" in capsys.readouterr().err.lower()


def test_main_python_blocks_exit_code_follows_the_findings(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(check_doc_links, "REPO_ROOT", _doc_root(tmp_path, "def broken(:"))
    assert check_doc_links.main(["--python-blocks"]) == 1
    assert "docs/page.md" in capsys.readouterr().out
    monkeypatch.setattr(check_doc_links, "REPO_ROOT", _doc_root(tmp_path / "ok", "x = 1"))
    assert check_doc_links.main(["--python-blocks"]) == 0


def test_the_repository_python_blocks_pass_ruff():
    found = check_doc_links.python_block_findings(REPO_ROOT)
    assert found == [], "Python blocks in Markdown:\n" + "\n".join(found)


def test_ci_has_ruff():
    """CI installs Ruff (requirements-dev.txt): the real-tree check above must run there."""
    if os.environ.get("GITHUB_ACTIONS") != "true":
        pytest.skip("only asserted on CI")
    assert check_doc_links.find_ruff() is not None
