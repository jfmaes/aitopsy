"""Synthetic source-turn recall checks."""

import json
import sqlite3

import pytest

from aitopsy import telemetry
from aitopsy.config import config_from_mapping
from aitopsy.recall_evidence import evidence_hits, probes
from aitopsy.transcripts import export_transcripts
from aitopsy.transcripts_mcp import TranscriptStore, handle_rpc


def event(cid, turn, text):
    return dict(conv_id=cid, turn_index=turn, text=text, char_len=len(text))


def test_bounded_date_lookup():
    plan = probes("What did I say about the violet umbrella on 2024-02-29?")
    assert len(plan) == 2
    for p in plan:
        assert p["date_from"] == p["date_to"] == "2024-02-29"
        assert p["event_role"] == "user" and p["limit"] == 50
    assert "date_from" not in probes("violet umbrella on 2023-02-29")[0]
    assert probes("continue") == []


def test_turn_selection_and_fallback():
    baseline = [dict(conv_id="one", turn_index=6), dict(conv_id="two", turn_index=8)]
    query = "What did I mention about the violet umbrella?"
    events = [
        event("one", 3, "Violet umbrella on the shelf"),
        event("two", 4, "Delegated task violet umbrella"),
        event("three", 5, "Where is my violet umbrella?"),
    ]
    hits = evidence_hits(query, baseline, events + events)
    assert hits[0]["turn_index"] == 3
    assert {h["conv_id"]: h["turn_index"] for h in hits} == {"one": 3, "two": 8, "three": 5}
    assert all("text" not in h for h in hits)
    assert evidence_hits(query, [], events) == []


def test_rpc_abstains_without_database(tmp_path):
    store = TranscriptStore(tmp_path)
    payload = {
        "jsonrpc": "2.0",
        "id": 9,
        "method": "tools/call",
        "params": {"name": "recall_evidence", "arguments": {"query": "continue"}},
    }
    result = handle_rpc(store, payload)["result"]
    assert json.loads(result["content"][0]["text"])["hits"] == []
    payload["params"]["arguments"]["project"] = "restricted-scope"
    assert handle_rpc(store, payload)["result"]["isError"]


def test_tool_returns_pointers_and_propagates_deadline(tmp_path, monkeypatch):
    from aitopsy import recall

    store = TranscriptStore(tmp_path)
    monkeypatch.setattr(
        recall,
        "recall_conversations",
        lambda *a, **k: {"hits": [{"conv_id": "known", "turn_index": 3}], "abstained": False},
    )
    calls = []

    def search(root, **kw):
        calls.append(kw)
        return {"events": [event("known", 2, "blue violet umbrella")], "partial": True}

    monkeypatch.setattr(telemetry, "query_telemetry_events", search)
    payload = {
        "jsonrpc": "2.0",
        "id": 9,
        "method": "tools/call",
        "params": {"name": "recall_evidence", "arguments": {"query": "violet umbrella"}},
    }
    result = handle_rpc(store, payload, deadline=10**12)["result"]
    assert json.loads(result["content"][0]["text"]) == {
        "hits": [{"conv_id": "known", "turn_index": 2, "via": "user_role"}],
        "abstained": False,
        "partial": True,
    }
    assert len(calls) == 2 and all(c["deadline"] == 10**12 for c in calls)
    assert [c["query"] for c in calls] == ["umbrella", "violet"]
    assert all(c["limit"] == 50 and c["max_chars_per_event"] == 500 for c in calls)


def test_unrelated_identifier_does_not_replace_answer():
    hits = evidence_hits(
        "Which export problem was fixed in ticket ABC321?",
        [{"conv_id": "source", "turn_index": 3}],
        [event("wrong", 2, "export problem fixed in ticket ABC322")],
    )
    assert hits == [dict(conv_id="source", turn_index=3, via="recall")]


@pytest.mark.skipif(not telemetry.FTS5_AVAILABLE, reason="baseline recall requires FTS5")
def test_real_dated_evidence_validates_each_machine_once_per_request(tmp_path, monkeypatch):
    root, mirror = tmp_path / "home", tmp_path / "mirror"
    chats = root / ".claude" / "projects" / "-demo"
    chats.mkdir(parents=True)
    sessions = {
        "example": [
            ("08", "user", "Review settings for ticket ABC321."),
            ("08", "assistant", "ABC321. Violet umbrella, violet umbrella."),
            ("09", "user", "Use the violet umbrella for ABC321."),
            ("09", "user", "Violet umbrella for ABC322."),
            ("10", "user", "ABC321 violet umbrella"),
        ],
        "other": [("09", "user", "/private\nABC321 violet umbrella private canary.")],
    }
    for sid, turns in sessions.items():
        rows = [
            dict(type=role, uuid=f"{sid}-u{i}", sessionId=sid, cwd=str(tmp_path / "demo"),
                 timestamp=f"2026-03-{day}T10:0{i}:00Z", message=dict(role=role, content=text))
            for i, (day, role, text) in enumerate(turns)
        ]
        (chats / f"{sid}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
        )
    for machine in ("alpha", "beta"):
        result = export_transcripts(
            config_from_mapping({}), mirror, roots=[root], sources=("claude_code",),
            machine=machine, time_zone="UTC",
        )
        assert result["conversations"] == {"open": 1, "hidden": 1}

    store = TranscriptStore(mirror / "open")
    query = "ABC321 violet umbrella on 2026-03-09"
    payload = {
        "jsonrpc": "2.0", "id": 9, "method": "tools/call",
        "params": {"name": "recall_evidence", "arguments": {"query": query}},
    }
    validated = []
    original = telemetry._open_validated_machine_db

    def record(root, machine_dir, **kwargs):
        result = original(root, machine_dir, **kwargs)
        validated.append((machine_dir.name, result[0]))
        return result

    monkeypatch.setattr(telemetry, "_open_validated_machine_db", record)
    for partial in (False, True):
        if partial:
            # A failed second-generation validation must be noticed on the next request.
            (store.root / "beta" / telemetry.TELEMETRY_MANIFEST_NAME).write_text("{}")
        validated.clear()
        reply = handle_rpc(store, payload, deadline=10**12)["result"]
        assert not reply["isError"] and "private canary" not in str(reply)
        data = json.loads(reply["content"][0]["text"])
        assert data["partial"] is partial and not data["abstained"]
        hit, = data["hits"]
        assert set(hit) == {"conv_id", "turn_index", "via"}
        assert hit["turn_index"] == 2 and hit["via"] == "user_role"
        assert [name for name, _ in validated] == ["alpha", "beta"]
        for _, connection in validated:
            if connection is not None:
                with pytest.raises(sqlite3.ProgrammingError):
                    connection.execute("SELECT 1")
