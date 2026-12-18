"""Wave 9 W9-2: Git-HEAD anchor resolution (``pipeline.git_anchors``) on synthetic repos."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from aitopsy.pipeline import git_anchors as ga
from aitopsy.pipeline.git_anchors import (
    CHECKER_VERSION,
    anchor_identity,
    check_anchor,
    open_head,
    repo_literals,
)

APP = '''\
class Svc:
    def run(self):
        return 1


def load_helper():
    return Svc().run()


def dup_name():
    return 0


MAX_ITEMS = 3
'''


def _git(repo: Path, *args: str, stdin: bytes | None = None) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
    out = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid",
         "-c", "commit.gpgsign=false", "-c", "init.defaultBranch=main", *args],
        cwd=repo, env=env, input=stdin, capture_output=True, check=True,
    )
    return out.stdout.decode().strip()


def _write(repo: Path, rel: str, text: str) -> None:
    path = repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q")
    _write(root, "src/app.py", APP)
    _write(root, "src/other.py", "def dup_name():\n    return 1\n")
    _write(root, "scripts/run.sh", "echo hi\n")
    _write(root, "pkg/__init__.py", "")
    _write(root, "pkg/mod.py", "VALUE = 1\n")
    _write(root, "tests/test_x.py", "def test_a():\n    assert True\n")
    _write(root, "bad.py", "def (:\n")
    _write(root, "README.md", "readme\n")
    target = _git(root, "hash-object", "-w", "--stdin", stdin=b"src/app.py")
    _git(root, "add", "-A")
    _git(root, "update-index", "--add", "--cacheinfo", f"120000,{target},link.py")
    _git(root, "update-index", "--add", "--cacheinfo", f"160000,{'a' * 40},vendor/sub")
    _git(root, "commit", "-q", "-m", "one")
    return root


def _second_commit(root: Path) -> None:
    _git(root, "rm", "-q", "scripts/run.sh")
    _git(root, "mv", "src/app.py", "src/core.py")
    _git(root, "commit", "-q", "-m", "two")


def test_open_head_binds_toplevel_and_exact_oid(repo: Path) -> None:
    head = open_head(repo / "src")
    assert head.available and head.error is None and CHECKER_VERSION == "git_anchors.v1"
    assert head.root is not None and head.root.resolve() == repo.resolve()
    assert head.oid == _git(repo, "rev-parse", "HEAD") and len(head.oid) in (40, 64)


def test_non_repo_and_missing_workspace_are_clean_diagnostics(tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()
    for ws in (plain, tmp_path / "absent"):
        head = open_head(ws)
        assert not head.available and head.error == "not_a_git_repo" and head.oid is None
        assert check_anchor(head, "src/app.py") == "unknown"
        assert check_anchor(head, "--flag") == "irrelevant"


def test_head_unavailable_in_empty_repo(tmp_path: Path) -> None:
    root = tmp_path / "empty"
    root.mkdir()
    _git(root, "init", "-q")
    head = open_head(root)
    assert not head.available and head.error == "head_unavailable"
    assert check_anchor(head, "src/app.py") == "unknown"


def test_paths_lines_dirs_and_case(repo: Path) -> None:
    head = open_head(repo)
    for token in ("src/app.py", "src/app.py:3", "./src/app.py:3:5", "src/app.py#L2",
                  "src/", "scripts/run.sh", "README.md", "`src/app.py`"):
        assert check_anchor(head, token) == "live", token
    for token in ("src/gone.py", "src/App.py", "SRC/app.py", "nothere/", "docs/x.md:4"):
        assert check_anchor(head, token) == "missing", token
    assert check_anchor(head, "and/or") == "unknown"  # extension-less slash: never "missing"
    assert check_anchor(head, "pkg/mod") == "unknown"  # module path, not a tracked file/dir


def test_captured_head_is_immutable_across_commits(repo: Path) -> None:
    first = open_head(repo)
    _second_commit(repo)
    second = open_head(repo)
    assert first.oid != second.oid
    assert check_anchor(first, "scripts/run.sh") == "live"
    assert check_anchor(second, "scripts/run.sh") == "missing"
    assert check_anchor(first, "src/app.py:3") == "live"
    assert check_anchor(second, "src/app.py:3") == "missing"
    assert check_anchor(second, "src/core.py#Svc.run") == "live"
    assert check_anchor(second, "bash scripts/run.sh") == "missing"


def test_interpreter_operands_are_inspected_not_run(repo: Path) -> None:
    head = open_head(repo)
    assert check_anchor(head, "bash scripts/run.sh") == "live"
    assert check_anchor(head, "sh -x scripts/run.sh") == "live"
    assert check_anchor(head, "python3 -m pkg.mod") == "live"
    assert check_anchor(head, "python -m pkg") == "live"
    assert check_anchor(head, "python -m pkg.gone") == "missing"
    assert check_anchor(head, "python -m pytest") == "irrelevant"
    assert check_anchor(head, "uv run python -m pkg.mod") == "live"
    assert check_anchor(head, "uv run scripts/tool.py") == "missing"
    assert check_anchor(head, "pytest -k smoke tests/test_x.py::test_a") == "live"
    assert check_anchor(head, "pytest tests/test_x.py::test_missing") == "missing"
    assert check_anchor(head, "node app.js") == "missing"
    assert check_anchor(head, "python -c print(1)") == "irrelevant"
    assert check_anchor(head, "./scripts/run.sh --fast") == "live"
    assert not (repo / "ran").exists()


def test_python_symbols(repo: Path) -> None:
    head = open_head(repo)
    assert check_anchor(head, "src/app.py#Svc.run") == "live"
    assert check_anchor(head, "src/app.py::Svc::run") == "live"
    assert check_anchor(head, "src/app.py::load_helper") == "live"
    assert check_anchor(head, "src/app.py::MAX_ITEMS") == "live"
    assert check_anchor(head, "src/app.py#Svc.stop") == "missing"
    assert check_anchor(head, "src/gone.py#Svc.run") == "missing"
    assert check_anchor(head, "bad.py#anything") == "unknown"  # parse error
    assert check_anchor(head, "web/app.ts#render") == "unknown"  # unsupported language


def test_unqualified_definitions_unique_ambiguous_missing(repo: Path) -> None:
    head = open_head(repo)
    assert check_anchor(head, "load_helper()") == "live"
    assert check_anchor(head, "Svc.run()") == "live"
    assert check_anchor(head, "dup_name()") == "unknown"  # ambiguous across files
    # bad.py cannot be parsed, so the index is incomplete: absence is not provable.
    assert check_anchor(head, "never_defined()") == "unknown"
    assert check_anchor(head, "print()") == "irrelevant"


def test_unqualified_missing_when_index_complete(tmp_path: Path) -> None:
    root = tmp_path / "clean"
    root.mkdir()
    _git(root, "init", "-q")
    _write(root, "a.py", APP)
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "one")
    head = open_head(root)
    assert check_anchor(head, "never_defined()") == "missing"
    assert check_anchor(head, "dup_name()") == "live"


def test_symlinks_and_gitlinks_are_never_dereferenced(repo: Path) -> None:
    head = open_head(repo)
    assert check_anchor(head, "link.py") == "unknown"
    assert check_anchor(head, "link.py#Svc.run") == "unknown"
    assert check_anchor(head, "vendor/sub") == "unknown"
    assert check_anchor(head, "vendor/sub/inner.py") == "unknown"


def test_oversized_blob_and_scan_budget(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write(repo, "big.py", "x = 1\n" * 200_000 + "def big_fn():\n    pass\n")
    _git(repo, "add", "big.py")
    _git(repo, "commit", "-q", "-m", "big")
    head = open_head(repo)
    assert check_anchor(head, "big.py") == "live"
    assert check_anchor(head, "big.py#big_fn") == "unknown"
    assert check_anchor(head, "big_fn()") == "unknown"
    monkeypatch.setattr(ga, "SCAN_BUDGET", 10)
    fresh = open_head(repo)
    assert check_anchor(fresh, "load_helper()") == "unknown"
    assert check_anchor(fresh, "src/app.py#Svc.run") == "unknown"
    assert check_anchor(fresh, "src/app.py") == "live"


@pytest.mark.parametrize("token", [
    "/etc/passwd", "/abs/src/app.py", "C:\\x\\src\\app.py", "C:/x/src/app.py",
    "\\\\srv\\share\\src\\app.py", "../src/app.py", "src/../src/app.py", "file:///src/app.py",
    "file:src/app.py", "https://example.invalid/src/app.py", "$HOME/src/app.py",
    "~/src/app.py", "src/*.py", "src/app.py\x00", "src/a\npp.py", "python /abs/src/app.py",
    "echo $(id)", "%USERPROFILE%/src/app.py", "src\\app.py", "--path=/abs/src/app.py",
])
def test_rejected_tokens_never_resolve_by_suffix(repo: Path, token: str) -> None:
    assert check_anchor(open_head(repo), token) == "unknown"


@pytest.mark.parametrize("token", [
    "--verbose", "-x", "1.2.3", "v2", "2026", "git", "pytest", "make test", "git status",
    "hello", "", "  ", "e.g.", "Svc",
])
def test_irrelevant_tokens(repo: Path, token: str) -> None:
    assert check_anchor(open_head(repo), token) == "irrelevant"
    assert anchor_identity(token) is None


def test_caller_git_env_overrides_are_ignored(repo: Path, tmp_path: Path,
                                              monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "bogus"))
    monkeypatch.setenv("GIT_WORK_TREE", str(tmp_path))
    monkeypatch.setenv("GIT_OBJECT_DIRECTORY", str(tmp_path / "bogus-objects"))
    head = open_head(repo)
    assert head.available and check_anchor(head, "src/app.py#Svc.run") == "live"


def test_anchor_identity_dedups_equivalent_forms() -> None:
    assert anchor_identity("src/app.py:12") == anchor_identity("./src/app.py") == (
        "path:src/app.py")
    assert anchor_identity("src/app.py::Svc::run") == anchor_identity("src/app.py#Svc.run") == (
        "sym:src/app.py#Svc.run")
    assert anchor_identity("bash scripts/run.sh") == "path:scripts/run.sh"
    assert anchor_identity("python -m pkg.mod") == "mod:pkg.mod"
    assert anchor_identity("load_helper()") == "def:load_helper"
    assert anchor_identity("/etc/passwd") == "reject:/etc/passwd"


def test_repo_literals_extracts_repo_shaped_tokens_only() -> None:
    text = (
        "Run `bash scripts/run.sh` then edit src/app.py:12, see "
        "https://example.invalid/a/b.py and and/or Svc.run() also /abs/x.py, "
        "(pkg/mod.py) `git status` and v1.2.3."
    )
    assert repo_literals(text) == [
        "Svc.run()", "bash scripts/run.sh", "pkg/mod.py", "src/app.py:12",
    ]
    assert repo_literals("nothing to see here.") == []


def test_spanref_strings_are_never_anchors(repo: Path) -> None:
    refs = ["conv:1-2#0-10@abcd1234", "c1/x.jsonl:3-4#0-9@abcdef12", "src/app.py:1-2#0-5@0a1b2c3d"]
    head = open_head(repo)
    for ref in refs:
        assert check_anchor(head, ref) == "irrelevant" and anchor_identity(ref) is None
    assert repo_literals(f"Decided per `{refs[0]}` and {refs[1]}, {refs[2]}.") == []
