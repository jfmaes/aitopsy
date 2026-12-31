"""Synthetic compatibility checks for the transcript cache's code signature."""

import hashlib
import os
from pathlib import Path

import pytest

from aitopsy import transcripts as tr


def test_code_policy_sig_paths_and_edits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    top = tmp_path / "z.py"
    nested = tmp_path / "sub" / ("a\\b.py" if os.sep == "/" else "mod.py")
    nested.parent.mkdir()
    top.write_bytes(b"top")
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "ignored.py").touch()
    (tmp_path / "ignored.txt").touch()
    monkeypatch.setattr(tr, "__file__", str(top))

    for content in (b"one", b"edited"):
        nested.write_bytes(content)
        rows = ""
        for path in (nested, top):
            st = path.stat()
            rel = path.relative_to(tmp_path).as_posix()
            rows += f"{rel}:{st.st_size}:{st.st_mtime_ns}\n"
        assert tr._code_policy_sig() == hashlib.sha256(rows.encode()).hexdigest()[:32]


def test_code_policy_sig_missing_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tr, "__file__", str(tmp_path / "gone.py"))
    monkeypatch.setattr(os, "walk", lambda root: [(str(root), [], ["gone.py"])])
    assert tr._code_policy_sig() == hashlib.sha256(b"gone.py:-1:-1\n").hexdigest()[:32]
