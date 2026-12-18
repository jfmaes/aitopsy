"""Golden adversaries: anti-lazy ``work submit``, secret-canary airlock, sink retry idempotency."""

from __future__ import annotations

import copy
from pathlib import Path

import fixture_recipes as fr
import golden_driver as gd
import pytest
from fake_sink_server import FakeRemote, FakeSinkServer

from aitopsy.commands._common import update_config
from aitopsy.pipeline import parse_data_block

PLACEHOLDERS = ("${BEARER_TOKEN}", "${API_KEY}", "${DB_PASSWORD}", "<HOST>")


def _pull_cli(tmp_path: Path, **sections: dict) -> gd.Cli:
    cli = gd.Cli(tmp_path / "state", tmp_path / "config.toml")
    update_config(cli.config, {**gd.LOCAL_PULL, **sections})
    return cli


def _violations(payload: dict) -> set[str]:
    assert payload["error"]["code"] == "verification_failed", payload["error"]
    return {v["check"] for v in payload["error"]["details"]["violations"]}


def test_default_cloud_worker_lane_blocks_local_claims_without_egress(tmp_path: Path) -> None:
    """Mythos C1: the default ``worker_lane = cloud`` never receives local_only units."""
    home = tmp_path / "home"
    fr.claude_session(home, fr.SESSION_SHORT, fr.SHORT)
    cli = gd.Cli(tmp_path / "state", tmp_path / "config.toml")
    update_config(cli.config, {"inference": {"mode": "work_pull"}})  # worker_lane defaults
    plan = cli("plan-run", "--root", str(home))
    assert plan["accounting"]["UNACCOUNTED"] > 0
    err = cli("work", "claim", "--worker", "cloud-default", expect=6)
    assert err["error"]["code"] == "policy_blocked"
    assert err["error"]["details"] == {"rule": "cloud_egress_disabled", "worker_lane": "cloud"}
    update_config(cli.config, gd.LOCAL_PULL)  # an explicit local opt-in unblocks the queue
    assert cli("work", "claim", "--worker", "local")["lease"] is not None


def test_anti_lazy_adversaries_via_work_submit(tmp_path: Path) -> None:
    home = tmp_path / "home"
    fr.claude_session(home, fr.SESSION_MAIN, fr.LONG)
    fr.claude_session(home, fr.SESSION_SHORT, fr.SHORT)
    cli = _pull_cli(tmp_path)
    plan = cli("plan-run", "--root", str(home))
    claim = lambda: cli("work", "claim", "--worker", "adversary")["lease"]  # noqa: E731

    # 1) Fake tail receipt: echoes words that are not the challenged turn's opening.
    lease = claim()
    fake = gd.submission_for(lease)
    for row in fake["dispositions"]:
        row["tail_receipt"]["first_words"] = "nothing to see here at all ok"
    err = cli("work", "submit", lease["lease_id"], cli.write_json("fake.json", fake), expect=4)
    assert "C2_tail_receipt" in _violations(err)
    assert err["error"]["details"]["released_to"] == "RETRY_PENDING"

    # 2) Hallucinated quotes: plausible but non-verbatim sentences. With no valid candidate
    #    left the unit keeps the retry contract. (A mixed unit prunes and counts the bad
    #    sibling instead, on pull and direct paths alike: tests/unit/test_map_omissions.py.)
    lease = claim()
    halluc = gd.submission_for(lease)
    signal = next(d for d in halluc["dispositions"] if d["knowledge_verdict"] == "SIGNAL")
    for cand in signal["candidates"]:
        cand["quote"] = "the loader was rewritten from scratch to use lazy imports"
    mixed = cli("work", "submit", lease["lease_id"], cli.write_json("halluc.json", halluc))
    assert mixed["partial"] and mixed["candidates"] == 0
    assert "C3_quote" in {v["check"] for v in mixed["violations"]}
    assert mixed["isolated_units"] == [signal["unit"]]
    assert mixed["states"][signal["unit"]] == "RETRY_PENDING"
    assert sorted(mixed["states"].values()) == ["MAPPED_NO_SIGNAL", "RETRY_PENDING"]
    assert cli("verify", "--level", "quick", expect=4)["error"]["details"]["accounting"][
        "UNACCOUNTED"] > 0

    # 3) Positional-third lazy tail: accepted, but the tail is resliced into a map_tail pack.
    lease = claim()
    assert lease["units"] == [signal["unit"]]
    assert lease["payload"]["units"][0]["retry_checks"] == ["C3_quote"]
    lazy = gd.submission_for(lease, lazy=True)
    done = cli("work", "submit", lease["lease_id"], cli.write_json("lazy.json", lazy))
    assert done["accepted"] and len(done["resliced"]) == 1 and len(done["tail_packs"]) == 1
    dup = cli("work", "submit", lease["lease_id"], cli.write_json("lazy2.json", lazy))
    assert dup["duplicate"] is True
    changed = copy.deepcopy(lazy)
    changed["dispositions"][0]["episodes"][0]["intent"] = "something else"
    conflict = cli("work", "submit", lease["lease_id"], cli.write_json("c.json", changed), expect=5)
    assert conflict["error"]["code"] == "lease_error"

    tail = claim()
    data = parse_data_block(tail["messages"][1]["content"])
    assert data["kind"] == "map_tail" and data["units"][0]["turn_start"] == 8
    child = gd.submission_for(tail)
    assert [c["kind"] for c in child["dispositions"][0]["candidates"]] == ["rule"]
    assert cli("work", "submit", tail["lease_id"], cli.write_json("tail.json", child))["accepted"]
    assert claim() is None

    run = gd.finish_run(cli, plan["plan_id"])
    assert run["status"] == "COMPLETED", run["verify"]["violations"]
    verify = cli("verify", "--level", "all")
    assert verify["ok"] and verify["accounting"]["UNACCOUNTED"] == 0
    assert verify["accounting"]["segment_states"] == {"MAPPED_SIGNAL": 1, "MAPPED_NO_SIGNAL": 1}
    assert sum(run["store_diff"]["counts"].values()) == 2  # head claim + recovered tail rule


def _raw_state_bytes(state: Path) -> bytes:
    """Every byte the kernel persisted (DBs, -wal files, objects, reports), minus snapshots."""
    return b"\n".join(
        p.read_bytes() for p in sorted(state.rglob("*"))
        if p.is_file() and "snapshots" not in p.relative_to(state).parts
    )


def test_secret_canaries_never_leave_the_airlock(tmp_path: Path) -> None:
    canary = fr.Canaries()
    home = tmp_path / "home"
    fr.claude_session(home, fr.SESSION_SECRET, fr.secret_dialog(canary), project="-work-deploy",
                      cwd="/work/deploy")
    raw_source = b"".join(p.read_bytes() for p in home.rglob("*.jsonl"))
    assert all(c.encode() in raw_source for c in canary.all())  # the canaries are really there
    vault = tmp_path / "vault"
    with FakeSinkServer() as server:
        cli = _pull_cli(
            tmp_path,
            privacy={"default_lane": "cloud", "allow_cloud_egress": True},
            sink={"kind": "external_http", "destination": server.url,
                  "options": {"lanes": ["cloud"]}},
        )
        plan = cli("plan-run", "--root", str(home))
        lease = cli("work", "claim", "--worker", "cloud-worker")["lease"]
        egress = str(lease["messages"]) + str(lease["payload"])
        assert not any(c in egress for c in canary.all())  # worker egress is parameterized
        assert "${API_KEY}" in egress and "${DB_PASSWORD}" in egress
        sub = cli.write_json("secret.json", gd.submission_for(lease))
        assert cli("work", "submit", lease["lease_id"], sub)["accepted"]
        run = gd.finish_run(cli, plan["plan_id"])
        assert run["status"] == "COMPLETED", run["verify"]["violations"]
        assert run["compile"]["artifacts"].get("blocked_secret", 0) == 0
        assert run["verify"]["invariants"]["I7"]["ok"]
        synced = cli("sync")
        assert synced["ok"] and synced["committed"] == 2 and synced["blocked"] == 0
        assert {i["outcome"] for i in synced["items"]} == {"committed"}
        assert all(d["document"]["lane"] == "cloud" for d in server.remote.docs.values())
        traffic = server.remote.raw_traffic()

    update_config(cli.config, {"sink": {"kind": "markdown_vault", "destination": str(vault),
                                        "options": {}}})
    assert gd.finish_run(cli, plan["plan_id"], resume=True)["status"] == "COMPLETED"
    assert cli("sync")["committed"] == 2
    markdown = "\n".join(p.read_text(encoding="utf-8") for p in vault.rglob("*.md"))

    for placeholder in PLACEHOLDERS:
        assert placeholder in traffic and placeholder in markdown, placeholder
    state = cli.state_dir
    scans = {
        "projection": gd.sqlite_text_dump(state / "projection.sqlite"),
        "board": gd.sqlite_text_dump(state / "blackboard.sqlite"),
        "board_tables": gd.sqlite_text_dump(
            state / "blackboard.sqlite", ("artifacts", "objects", "sink_outbox", "candidates")),
        "http": traffic, "markdown": markdown,
    }
    raw = _raw_state_bytes(state)
    for secret in canary.all():
        assert secret.encode() not in raw, "raw canary persisted in kernel state"
        for where, text in scans.items():
            assert secret not in text, f"canary leaked into {where}"
    assert cli("verify", "--level", "all")["ok"]


@pytest.mark.parametrize("fault", ["fail_puts", "lose_acks"])
def test_sink_transient_failure_then_idempotent_retry(tmp_path: Path, fault: str) -> None:
    home = tmp_path / "home"
    fr.claude_session(home, fr.SESSION_CODEX, fr.CODEX_DIALOG)  # exactly one knowledge doc
    remote = FakeRemote(**{fault: 1})
    with FakeSinkServer(remote) as server:
        cli = _pull_cli(tmp_path, sink={"kind": "external_http", "destination": server.url})
        _plan, run = gd.mode_a(cli, home)
        assert run["status"] == "COMPLETED", run["verify"]["violations"]
        assert run["compile"]["artifacts"]["enqueued"] == 1

        first = cli("sync")
        assert first["failed"] == 1 and first["committed"] == 0 and not first["ok"]
        assert cli("report", "--full")["outbox"] == {"FAILED_RETRYABLE": 1}
        assert cli("next")["facts"]["outbox_pending"] == 1
        assert cli("sync")["failed"] + cli("sync")["committed"] == 0  # still backing off

        retry = cli("sync", "--retry")
        assert retry["ok"] and retry["failed"] == 0
        outcome = "reconciled" if fault == "lose_acks" else "committed"
        assert [i["outcome"] for i in retry["items"]] == [outcome]
        assert cli("report", "--full")["outbox"] == {"COMMITTED": 1}
        assert len(remote.docs) == 1  # exactly one remote document, zero duplicates
        assert remote.put_count == (1 if fault == "lose_acks" else 2)
        again = cli("sync", "--retry")
        assert again["committed"] + again["failed"] + again["reconciled"] == 0
        assert len(remote.docs) == 1
        assert cli("verify", "--level", "all")["ok"]
