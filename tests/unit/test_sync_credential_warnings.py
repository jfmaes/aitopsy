import base64

import pytest

from aitopsy.commands.ux_cmd import sync_credential_warnings
from aitopsy.config import SyncConfig


@pytest.mark.parametrize("value", [None, "  "])
def test_only_expired_lane_needs_renewal(monkeypatch, value):
    sync = SyncConfig(
        backend="aitopsy_server", lanes=["open", "private"],
        token_env="FIXTURE_OPEN", private_token_env="FIXTURE_PRIVATE",
    )
    if value is None:
        monkeypatch.delenv("FIXTURE_OPEN", raising=False)
    else:
        monkeypatch.setenv("FIXTURE_OPEN", value)
    payload = base64.urlsafe_b64encode(b'{"exp":1}').decode().rstrip("=")
    expired = f"head.{payload}.tail"
    monkeypatch.setenv("FIXTURE_PRIVATE", expired)

    missing, stale = sync_credential_warnings(sync)
    message, fix = missing
    assert "missing token in this process" in message
    assert "scheduled service may use different credentials" in message
    assert "FIXTURE_OPEN" in fix and "renew" not in fix.lower()
    assert "expired" in stale[0] and "Renew" in stale[1] and "FIXTURE_PRIVATE" in stale[1]
    assert expired not in str((missing, stale))
