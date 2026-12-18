"""``aitopsy review-signals`` on stores: one web archive, or one native store's unbound chats.

An imported ChatGPT archive is reviewed one store at a time, only by an explicitly private
reader, listed with opaque ids and counts only; exact store ids are required; a mixed
archive is refused; identity content of an unknown compartment never shows; two archives
are never pooled. With ``--unassigned`` a native store (Antigravity transcripts without any
workspace) is read only through its unbound conversations. Ordinary search and MCP keep
refusing these compartments, and nothing is ever written.
"""

from __future__ import annotations

import json
import shlex
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from signal_fixtures import Profile, antigravity, chatgpt_export, map_run

ORDERS = "Keep the invoice retry window in src/billing.py at 45 seconds for nightly runs."
GARDEN = "We decided to water the greenhouse seedlings every morning at six."
EMAIL_TURN = ("I live in Porto and you can reach me at dana.ferreira@quillmail.test. "
              "We decided to send the invoice export every Monday in src/billing.py.")
UNBOUND = "Never retry the payment webhook more than three times in src/pay.py."
BOUND = "BOUND_ONLY_TEXT we decided to pin the parser in src/parse.py to version 2.1."


def _import(profile: Profile, name: str, conversations: list[tuple[str, list[Any]]]) -> str:
    archive = chatgpt_export(profile.tmp / name, conversations)
    return str(profile.cli("import-export", str(archive))["store_id"])


def _archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, mode: str = "none"
             ) -> tuple[Profile, str]:
    profile = Profile(tmp_path, monkeypatch, mode=mode, worker_lane="private")
    store = _import(profile, "export.zip", [
        ("Billing retries", [("user", "How long should invoice retries wait in src/billing.py?"),
                             ("assistant", ORDERS)]),
        ("Greenhouse", [("user", GARDEN), ("assistant", "That schedule sounds fine.")]),
        ("Contact", [("user", EMAIL_TURN),
                     ("assistant", "Understood, the export stays in src/billing.py.")]),
    ])
    return profile, store


def _reopen(profile: Profile, item: dict[str, Any], key: str) -> None:
    argv = shlex.split(item["open"])
    assert argv[:2] == ["aitopsy", "show"]
    assert argv[argv.index("--project") + 1] == key and argv[argv.index("--lane") + 1] == \
        "private"
    opened = profile.cli(*argv[1:])
    assert opened["verified"] is True and opened["text"] == item["text"]


def test_an_archive_is_listed_opaquely_and_read_only_by_a_private_reader(
        tmp_path, monkeypatch) -> None:
    profile, store = _archive(tmp_path, monkeypatch)
    profile.plan()
    before = profile.state_digest()
    for lane in (None, "cloud", "local_only"):
        extra = () if lane is None else ("--max-lane", lane)
        assert profile.cli.refused("review-signals", "--list-sources", *extra)["code"] \
            == "policy_blocked"
        assert profile.cli.refused("review-signals", "--store", store, *extra)["code"] \
            == "policy_blocked"
    listed = profile.signals("--list-sources", "--max-lane", "private")
    assert listed["sources"] == [{"store_id": store, "harness": "chatgpt_export",
                                  "conversations": 3}]
    text = json.dumps(listed)
    for word in ("Billing", "Greenhouse", "Contact", "billing.py", "export.zip", "inbox",
                 str(profile.root)):
        assert word not in text
    key = f"__unknown__:{store}"
    data = profile.signals("--store", store, "--max-lane", "private")
    assert sorted(i["text"] for i in data["items"]) == sorted([
        "How long should invoice retries wait in src/billing.py?", ORDERS, GARDEN])
    assert data["scope"]["kind"] == "web_archive" and data["scope"]["store_id"] == store
    for item in data["items"]:
        assert item["lane"] == "private" and item["review_only"] is True
        assert item["harness"] == "chatgpt_export"
        _reopen(profile, item, key)
    assert profile.cli.refused("search", "invoice", "--project", key, "--max-lane",
                               "private")["code"] == "usage_error"
    assert profile.cli.refused("review-signals", "--project", key, "--max-lane",
                               "private")["code"] == "usage_error"
    assert profile.state_digest() == before


def test_identity_content_of_an_unknown_compartment_never_shows(tmp_path, monkeypatch) -> None:
    profile, store = _archive(tmp_path, monkeypatch)
    profile.plan()
    data = profile.signals("--store", store, "--max-lane", "private")
    text = json.dumps(data)
    for word in ("Porto", "quillmail", "dana", "Understood", "every Monday"):
        assert word not in text  # the whole turn is withheld, its harmless sentence too
    counts = profile.signals("--store", store, "--max-lane", "private", "--limit", "0")
    assert counts["counts"]["turns_identity"] == 1
    assert store not in json.dumps(counts) and "billing" not in json.dumps(counts)
    assert profile.signals("Porto", "--store", store, "--max-lane", "private")["items"] == []


def test_archives_are_never_pooled(tmp_path, monkeypatch) -> None:
    profile, first = _archive(tmp_path, monkeypatch)
    second = _import(profile, "second.zip", [
        ("Rotation", [("user", "We decided to rotate the archive keys every ninety days."),
                      ("assistant", "Rotation every ninety days is noted.")])])
    profile.plan()
    listed = profile.signals("--list-sources", "--max-lane", "private")
    assert [s["store_id"] for s in listed["sources"]] == sorted([first, second])
    one = profile.signals("--store", first, "--max-lane", "private")
    assert "rotate" not in json.dumps(one)
    assert profile.signals("rotate", "--store", first, "--max-lane", "private")["items"] == []
    two = profile.signals("--store", second, "--max-lane", "private")
    assert [i["text"] for i in two["items"]] == [
        "We decided to rotate the archive keys every ninety days."]
    assert "greenhouse" not in json.dumps(two).lower()


def test_store_ids_must_be_exact(tmp_path, monkeypatch) -> None:
    profile, store = _archive(tmp_path, monkeypatch)
    profile.plan()
    for raw in ("chatgpt", "chatgpt_export", "__unknown__", f"__unknown__:{store}",
                f"{store}*", store.upper(), f" {store}", store[:-1], store[:-1] + "%",
                "chatgpt_export:0123456789ab", "plugin_export:0123456789ab"):
        error = profile.cli.refused("review-signals", "--store", raw, "--max-lane", "private")
        assert error["code"] in ("usage_error", "policy_blocked"), raw
    assert profile.cli.refused("review-signals", "--unassigned", "--store", store,
                               "--max-lane", "private")["details"]["rule"] == "store.web_archive"


def test_a_mixed_archive_is_refused_and_not_listed(tmp_path, monkeypatch) -> None:
    profile, store = _archive(tmp_path, monkeypatch)
    profile.plan()
    with closing(sqlite3.connect(profile.cli.board)) as db:  # one chat bound elsewhere
        db.execute("UPDATE conversations SET project_key = 'ledger-12345678' WHERE conv_id = "
                   "(SELECT MIN(conv_id) FROM conversations WHERE store_id = ?)", (store,))
        db.commit()
    error = profile.cli.refused("review-signals", "--store", store, "--max-lane", "private")
    assert error["details"]["rule"] == "store.mixed"
    listed = profile.signals("--list-sources", "--max-lane", "private")
    assert listed["sources"] == [] and listed["sources_withheld"] == 1


def test_empty_archive_member_does_not_hide_healthy_siblings(tmp_path, monkeypatch) -> None:
    profile = Profile(tmp_path, monkeypatch, worker_lane="private")
    store = _import(profile, "vacant.zip", [
        ("No messages", []),
        ("Orders", [("assistant", ORDERS)]),
        ("Seedlings", [("user", GARDEN)]),
    ])
    profile.plan()
    before = profile.state_digest()
    listed = profile.signals("--list-sources", "--max-lane", "private")
    assert listed["sources"] == [{"store_id": store, "harness": "chatgpt_export",
                                  "conversations": 2}]
    data = profile.signals("--store", store, "--max-lane", "private")
    assert {i["text"] for i in data["items"]} == {ORDERS, GARDEN}
    for item in data["items"]:
        _reopen(profile, item, f"__unknown__:{store}")
    assert profile.state_digest() == before

    # A missing project on a populated record is a real conflict. Even a bad
    # ledger row must not hide the conflict when that conversation has evidence.
    with closing(sqlite3.connect(profile.cli.board)) as db:
        cid = db.execute("SELECT MIN(conv_id) FROM conversations WHERE project_key IS NOT NULL "
                         "AND store_id = ?", (store,)).fetchone()[0]
        db.execute("UPDATE conversations SET project_key=NULL WHERE conv_id=?", (cid,))
        db.execute("UPDATE chat_ledger SET turn_count=0, state='EXCLUDED_EMPTY' WHERE conv_id=?",
                   (cid,))
        db.commit()
    err = profile.cli.refused("review-signals", "--store", store, "--max-lane", "private")
    assert err["details"]["rule"] == "store.mixed"


def test_archive_citations_follow_the_worker(tmp_path, monkeypatch) -> None:
    profile, store = _archive(tmp_path, monkeypatch, mode="work_pull")
    run = profile.plan()
    assert map_run(profile, run, [ORDERS]) == 1
    cited = profile.signals("--store", store, "--max-lane", "private", "--coverage", "cited")
    assert [i["text"] for i in cited["items"]] == [ORDERS]
    _reopen(profile, cited["items"][0], f"__unknown__:{store}")
    uncited = profile.signals("--store", store, "--max-lane", "private", "--coverage",
                              "uncited")
    assert ORDERS not in [i["text"] for i in uncited["items"]]
    assert GARDEN in [i["text"] for i in uncited["items"]]


# -- a native store's conversations without a project ----------------------------------------
def _native(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **kw: Any) -> tuple[Profile, str]:
    profile = Profile(tmp_path, monkeypatch, **kw)
    antigravity(profile.home, 1, [("USER_INPUT", UNBOUND),
                                  ("PLANNER_RESPONSE", "I will cap the retries in src/pay.py."),
                                  ("USER_INPUT", "We decided to keep the quarkline adapter "
                                                 "in src/adapter.py.")])
    antigravity(profile.home, 2, [("USER_INPUT", BOUND),
                                  ("PLANNER_RESPONSE", "Pinned in src/parse.py.")],
                workspace=profile.work)
    profile.plan()
    stores = {str(r[0]) for r in profile.cli.query(
        "SELECT store_id FROM conversations WHERE store_id LIKE 'antigravity:%'")}
    assert len(stores) == 1
    return profile, stores.pop()


def test_native_unbound_conversations_need_the_explicit_opt_in(tmp_path, monkeypatch) -> None:
    profile, store = _native(tmp_path, monkeypatch)
    before = profile.state_digest()
    error = profile.cli.refused("review-signals", "--store", store, "--max-lane", "private")
    assert error["details"]["rule"] == "store.native"
    assert profile.cli.refused("review-signals", "--unassigned", "--store", store)["code"] \
        == "policy_blocked"
    assert profile.signals("--list-sources", "--max-lane", "private")["sources"] == []
    listed = profile.signals("--unassigned", "--list-sources", "--max-lane", "private")
    assert listed["sources"] == [{"store_id": store, "harness": "antigravity",
                                  "conversations": 1}]
    data = profile.signals("--unassigned", "--store", store, "--max-lane", "private")
    assert [i["text"] for i in data["items"]] == [
        UNBOUND, "We decided to keep the quarkline adapter in src/adapter.py."]
    assert "BOUND_ONLY_TEXT" not in json.dumps(data) and data["scope"]["kind"] == \
        "unassigned_native"
    for item in data["items"]:
        _reopen(profile, item, f"__unknown__:{store}")
    bound = profile.signals("BOUND_ONLY_TEXT", "--project", profile.key)
    assert [i["text"] for i in bound["items"]] == [BOUND]  # still its project's, not the store's
    assert profile.state_digest() == before


def test_native_review_applies_restricted_terms_and_withdrawals(tmp_path, monkeypatch) -> None:
    profile, store = _native(tmp_path, monkeypatch, privacy='restricted_terms = ["quarkline"]')
    data = profile.signals("--unassigned", "--store", store, "--max-lane", "private")
    assert [i["text"] for i in data["items"]] == [UNBOUND]
    counts = profile.signals("--unassigned", "--store", store, "--max-lane", "private",
                             "--limit", "0")["counts"]
    assert counts["withheld_restricted"] == 1
    conv = profile.conv(UNBOUND)
    profile.cli("suppress", "--conv-ids", conv, "--reason", "OPERATOR_RETRACT")
    assert profile.signals("--unassigned", "--store", store, "--max-lane",
                           "private")["items"] == []
    assert profile.signals("--unassigned", "--list-sources", "--max-lane",
                           "private")["sources"] == []
