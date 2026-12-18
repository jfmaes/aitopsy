"""Golden-suite isolation: every scenario runs against a synthetic temp home."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _hermetic_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Point HOME / XDG / AITOPSY_* at ``tmp_path`` so no scenario can read a real profile."""
    for key in ("AITOPSY_STATE_DIR", "AITOPSY_CONFIG", "AITOPSY_CACHE_DIR"):
        monkeypatch.delenv(key, raising=False)
    fake_home = tmp_path / "os-home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    for key in ("XDG_STATE_HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_DATA_HOME"):
        monkeypatch.setenv(key, str(tmp_path / "xdg" / key.lower()))
