from datetime import UTC, datetime

from aitopsy.commands.ux_cmd import WEB_EXPORT_REMEDY, web_export_warnings


def _lane(stamp: str | None, count: int = 1, name: str = "chatgpt_export") -> dict:
    return {"harnesses": {name: {"conversations": count, "latest_activity": stamp}}}


def test_unknown_once_per_indexed_web_provider_without_usable_dates() -> None:
    warning, = web_export_warnings([
        _lane(None), _lane("invalid"), _lane("2001-01-01"),
        _lane("2001-01-01T00:00:00Z", count=0),
        _lane(None, count=0, name="claude_export"), _lane(None, name="codex"),
    ])
    assert "WEB EXPORT UNKNOWN" in warning and "chatgpt" in warning
    assert "STALE" not in warning and "2001" not in warning and "invalid" not in warning
    assert "aitopsy transcripts" in WEB_EXPORT_REMEDY and "aitopsy status" in WEB_EXPORT_REMEDY


def test_newest_valid_activity_wins_across_lanes() -> None:
    rows = [_lane("2001-01-01T23:00:00Z"), _lane(None), _lane("2001-01-02T00:00:00+02:00")]
    assert web_export_warnings(rows) == [
        "WEB EXPORT STALE: chatgpt_export newest indexed conversation "
        "2001-01-01T23:00:00Z is over 30 days old."
    ]
    assert web_export_warnings([_lane(datetime.now(UTC).isoformat()), *rows]) == []
