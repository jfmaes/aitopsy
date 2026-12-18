"""Use disposable profiles before any unit, module or deployment fixture runs."""

from collections.abc import Iterator

import pytest


@pytest.fixture(scope="session", autouse=True)
def _synthetic_profiles(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    # WSL also looks for a Windows home independently of HOME and USERPROFILE.
    # Give it an explicit empty profile so a test that omits --root cannot
    # discover a developer's real Windows chat stores.
    root = tmp_path_factory.mktemp("profiles")
    with pytest.MonkeyPatch.context() as env:
        for key in ("AITOPSY_CONFIG", "AITOPSY_STATE_DIR", "AITOPSY_CACHE_DIR"):
            env.delenv(key, raising=False)
        for key in ("HOME", "AITOPSY_WINDOWS_HOME", "APPDATA", "LOCALAPPDATA",
                    "XDG_DATA_HOME", "XDG_CACHE_HOME", "XDG_STATE_HOME", "XDG_CONFIG_HOME"):
            folder = root / key.lower()
            folder.mkdir()
            env.setenv(key, str(folder))
        env.setenv("USERPROFILE", str(root / "home"))
        yield
