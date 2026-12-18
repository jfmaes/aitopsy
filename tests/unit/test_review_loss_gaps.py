"""``review-loss``: why active decisions lack a document, and what delivery is proven.

``missing_decision_*`` partitions ``decisions_without_document`` (first reason wins:
restricted, suppressed, withdrawn, held, draft, unexplained) on schema-009 and current
boards; restricted, suppressed and withdrawn decisions are never named, nor the units of
their evidence. ``delivery_*`` partitions ``documents_deliverable`` (a support check
only) by the latest outbox operation per destination, its envelope and its receipt.
"""

from __future__ import annotations

import contextlib
import itertools
import json
from pathlib import Path
from typing import Any

import pytest
from loss_board_fixtures import PROJECT, Case, board_path, files, seed, write
from proposal_fixtures import isolate, make_cli
from pull_session_fixtures import Cli as PullCli
from pull_session_fixtures import finish, write_session

from aitopsy.board import outbox
from aitopsy.board.connection import connect, immediate
from aitopsy.board.migrate import schema_version
from aitopsy.board.objects import ObjectStore
from aitopsy.config import load_config
from aitopsy.domain.backend import ReceiptStatus
from aitopsy.paths import resolve_paths
from aitopsy.pipeline import delivery
from aitopsy.pipeline.loss_delivery import DeliveryLedger
from aitopsy.pipeline.loss_review import COUNTERS, DELIVERY_COUNTERS, GAPS

RESTRICTED = "omitco"
FACT = "Keep the harbour tide tables in src/tides.py next to the nightly loader."


def _restrict(root: Path) -> None:
    config = root / "config.toml"
    config.write_text(config.read_text() + f'\n[privacy]\nrestricted_terms=["{RESTRICTED}"]\n')


_SEQ = itertools.count(1)


def _decision(root: Path, did: str, *, refs: list[str], project: str = PROJECT,
              run: str = "r", superseded_by: str | None = None) -> str:
    aid = outbox.decision_artifact_id(project, did)
    write(root, "INSERT INTO decision_records (decision_id, project_key, statement, status, "
          "superseded_by, span_refs_json, created_at) VALUES (?, ?, 'Private fixture "
          "statement', ?, ?, ?, 'n')",
          (did, project, "SUPERSEDED" if superseded_by else "ACTIVE", superseded_by,
           json.dumps(refs)))
    write(root, "INSERT INTO project_folds (project_key, seq, run_id, op_kind, new_id, "
          "created_at) VALUES (?, ?, ?, 'ADD_DECISION', ?, 'n')",
          (project, next(_SEQ), run, did))
    return aid


def _artifact(root: Path, aid: str, status: str, *, project: str = PROJECT,
              body_hash: str) -> None:
    write(root, "INSERT INTO artifacts (artifact_id, kind, title, body_hash, privacy_lane, "
          "status, run_id, created_at, updated_at, project_key) VALUES (?, 'knowledge_doc', "
          "'Fixture', ?, 'local_only', ?, 'r', 'n', 'n', ?)", (aid, body_hash, status, project))


def _outcome(root: Path, did: str, aid: str | None, outcome: str, *, run: str = "r",
             project: str = PROJECT) -> None:
    write(root, "INSERT INTO decision_outcomes (run_id, project_key, decision_id, artifact_id, "
          "outcome, reason, recorded_at) VALUES (?, ?, ?, ?, ?, ?, 'n')",
          (run, project, did, aid, outcome, "fixture_" + outcome.lower()))


def _body_hash(root: Path) -> str:
    with contextlib.closing(connect(board_path(root), readonly=True)) as db:
        return str(db.execute("SELECT body_hash FROM artifacts LIMIT 1").fetchone()[0])


@pytest.mark.parametrize("latest", [False, True])
def test_missing_documents_are_partitioned_and_withheld_ones_never_named(
        tmp_path, monkeypatch, latest: bool) -> None:
    root = isolate(monkeypatch, tmp_path)
    cli = make_cli(root, mode="none")
    _restrict(root)
    labels = seed(root, {
        "doc": Case(FACT, [("human_typed", "text", FACT)], cite=0),
        "plain": Case(FACT, [("human_typed", "text", FACT)], cite=0, document=False),
        "withdrawn_conv": Case(FACT, [("human_typed", "text", FACT)], cite=0, document=False,
                               state="QUARANTINED"),
        "open_conv": Case(FACT, [("human_typed", "text", FACT)], cite=0, document=False,
                          state="QUARANTINED"),
    }, latest=latest)
    ref = [labels["plain"]["refs"][0]]
    hidden_ref = [labels["withdrawn_conv"]["refs"][0]]
    body = _body_hash(root)
    expected = dict.fromkeys(GAPS, 0)
    named: set[str] = set()
    hidden: set[str] = set()

    def add(did: str, gap: str | None, **kw: Any) -> str:
        if gap is not None:
            expected[gap] += 1
            (named if gap in ("held", "draft", "unexplained") else hidden).add(did)
        return _decision(root, did, **kw)

    add("d-absent", "unexplained", refs=ref)
    aid = add("d-withdrawn", "withdrawn", refs=hidden_ref)
    _artifact(root, aid, "RETRACTED", body_hash=body)
    aid = add("d-archived", "withdrawn", refs=ref)
    _artifact(root, aid, "ARCHIVED", body_hash=body)
    aid = add("d-draft", "draft", refs=ref)
    _artifact(root, aid, "DRAFT", body_hash=body)
    aid = add("d-tombstoned", "suppressed", refs=ref)  # suppressed beats withdrawn
    _artifact(root, aid, "RETRACTED", body_hash=body)
    write(root, "INSERT INTO artifact_suppressions (project_key, target_kind, target_id, "
          "reason, prior_status, artifact_version, body_hash, evidence_hash, suppressed_at) "
          "VALUES (?, 'artifact', ?, 'OPERATOR_RETRACT', 'VERIFIED', 1, ?, ?, 'n')",
          (PROJECT, aid, body, "0" * 64))
    add("d-omitco", "restricted", refs=ref, project=f"{RESTRICTED}-data")
    aid = add("d-live", None, refs=ref)
    _artifact(root, aid, "VERIFIED", body_hash=body)  # a document, even if held today
    add("d-old", None, refs=ref, superseded_by="d-live")  # not active: not counted
    if latest:
        aid = add("d-held", "held", refs=ref)
        _outcome(root, "d-held", aid, "HELD")
        aid = add("d-held-draft", "held", refs=ref)  # held beats draft
        _artifact(root, aid, "DRAFT", body_hash=body)
        _outcome(root, "d-held-draft", aid, "HELD")
        aid = add("d-withdrawn-held", "withdrawn", refs=ref)  # withdrawn beats held
        _artifact(root, aid, "RETRACTED", body_hash=body)
        _outcome(root, "d-withdrawn-held", aid, "HELD")
        aid = add("d-suppressed", "suppressed", refs=ref)
        _outcome(root, "d-suppressed", aid, "SUPPRESSED")
        aid = add("d-omitco-held", "restricted", refs=ref, project=f"{RESTRICTED}-ops")
        _outcome(root, "d-omitco-held", aid, "SUPPRESSED", project=f"{RESTRICTED}-ops")
        # Rows of another run, or naming another artifact, explain nothing here.
        aid = add("d-elsewhere", "unexplained", refs=ref)
        _outcome(root, "d-elsewhere", aid, "HELD", run="r0")
        add("d-mismatch", "unexplained", refs=ref)
        _outcome(root, "d-mismatch", "ar_other", "HELD")
    before = files(root)
    counts_only = cli("review-loss", "--run", "r", "--limit", "0")
    detail = cli("review-loss", "--run", "r", "--limit", "200")
    c = detail["counts"]
    assert counts_only["counts"] == c and set(counts_only) == {"schema", "ok", "limit", "counts"}
    assert {g: c[f"missing_decision_{g}"] for g in GAPS} == expected
    assert c["decisions_without_document"] == sum(expected.values())
    assert c["decisions_active"] == sum(expected.values()) + 1  # d-live has a document
    decisions = {e["decision"]: e for e in detail["examples"] if e["kind"] == "decision"}
    assert set(decisions) == named
    assert all(e["reason"] == "no_active_document" and e["gap"] in ("held", "draft",
                                                                    "unexplained")
               for e in decisions.values())
    text = json.dumps(detail)
    for did in hidden:
        assert did not in text
    for word in (RESTRICTED, "Private fixture", labels["withdrawn_conv"]["conv"]):
        assert word not in text  # nor the units of a withdrawn decision's evidence
    units = [e["unit"] for e in detail["examples"] if e["kind"] == "unit"]
    assert units == [f"{labels['open_conv']['conv']}/0"]
    assert files(root) == before
    if not latest:
        with contextlib.closing(connect(board_path(root), readonly=True)) as db:
            assert schema_version(db) == 9  # read in place, never migrated


def test_restricted_workspaces_and_suppressed_units_are_never_listed(tmp_path,
                                                                     monkeypatch) -> None:
    root = isolate(monkeypatch, tmp_path)
    cli = make_cli(root, mode="none")
    labels = seed(root, {
        "quiet": Case(FACT, [("human_typed", "text", FACT)], document=False,
                      state="QUARANTINED", suppress=((-1, -1),)),
        "partial": Case(FACT, [("human_typed", "text", FACT), ("assistant", "text", "Noted.")],
                        document=False, state="RETRY_PENDING", suppress=((1, 1),)),
        "visible": Case(FACT, [("human_typed", "text", FACT)], document=False,
                        state="RETRY_PENDING"),
    })
    detail = cli("review-loss", "--run", "r", "--limit", "50")
    assert detail["counts"]["segments_quarantined"] == 1
    assert detail["counts"]["segments_pending"] == 2
    text = json.dumps(detail)
    assert labels["quiet"]["conv"] not in text and labels["partial"]["conv"] not in text
    assert [e["unit"] for e in detail["examples"]] == [f"{labels['visible']['conv']}/0"]


# -- delivery ---------------------------------------------------------------------------
def _store(root: Path, db: Any) -> ObjectStore:
    return ObjectStore(db, root / "state" / "objects")


def _envelope(root: Path, aid: str, *, version: int = 1, owner: str | None = None,
              route: str | None = None) -> str:
    with contextlib.closing(connect(board_path(root))) as db:
        art = db.execute("SELECT * FROM artifacts WHERE artifact_id = ?", (aid,)).fetchone()
        store = _store(root, db)
        body = store.get_text(str(art["body_hash"]))
        return delivery.write_envelope(
            store, artifact_id=aid, version=version, kind=art["kind"],
            project_key=art["project_key"], lane=art["privacy_lane"], bucket=art["bucket"],
            route_id=route, title=art["title"], body=body, owner_fp=owner)


def _queue(root: Path, aid: str, payload: str, *, sink: str = "sqlite",
           route: str | None = None, op: outbox.OutboxOp = outbox.OutboxOp.UPSERT,
           commit: bool = False, receipt: ReceiptStatus = ReceiptStatus.COMMITTED,
           detail: dict[str, Any] | None = None, claim: bool = False,
           fail: bool = False) -> int:
    with contextlib.closing(connect(board_path(root))) as db:
        item, _ = outbox.enqueue(db, sink, aid, payload, op=op, route_id=route)
        if commit or claim or fail:
            claimed = outbox.claim_item(db, item.outbox_id)
            assert claimed is not None
            if commit:
                outbox.mark_committed(db, item.outbox_id, detail=detail, status=receipt,
                                      claim_token=claimed.claim_token)
            elif fail:
                outbox.mark_failed(db, item.outbox_id, "fixture",
                                   claim_token=claimed.claim_token)
        return item.outbox_id


DELIVERABLE = {f"d{i}": Case(f"Set the export window in src/tides.py to {10 + i} minutes.",
                             [("human_typed", "text",
                               f"Set the export window in src/tides.py to {10 + i} minutes.")],
                             cite=0, aid=outbox.decision_artifact_id(PROJECT, f"dec-{i}"))
               for i in range(18)}


def _delivery(cli: Any) -> dict[str, int]:
    counts = cli("review-loss", "--run", "r", "--limit", "0")["counts"]
    assert sum(counts[k] for k in DELIVERY_COUNTERS) == counts["documents_deliverable"]
    return {k[len("delivery_"):]: counts[k] for k in DELIVERY_COUNTERS}


@pytest.mark.parametrize("latest", [False, True])
def test_delivery_partitions_documents_passing_the_support_check(tmp_path, monkeypatch,
                                                                 latest: bool) -> None:
    root = isolate(monkeypatch, tmp_path)
    cli = make_cli(root, mode="none")
    labels = seed(root, DELIVERABLE, latest=latest)
    aid = {k: v["aid"] for k, v in labels.items()}
    v1 = {k: _envelope(root, a) for k, a in aid.items()}
    expect: dict[str, str] = {}
    _queue(root, aid["d0"], v1["d0"], commit=True, detail={"version": 1})
    expect["d0"] = "receipted"
    _queue(root, aid["d1"], v1["d1"])
    expect["d1"] = "queued"
    _queue(root, aid["d2"], v1["d2"], claim=True)
    expect["d2"] = "queued"  # in flight
    _queue(root, aid["d3"], v1["d3"], fail=True)
    expect["d3"] = "queued"  # retryable
    oid = _queue(root, aid["d4"], v1["d4"], commit=True, detail={"version": 1})
    write(root, "DELETE FROM sink_receipts WHERE outbox_id = ?", (oid,))
    expect["d4"] = "unconfirmed"  # committed, receipt missing
    _queue(root, aid["d5"], v1["d5"], commit=True, receipt=ReceiptStatus.ACCEPTED_ASYNC,
           detail={"version": 1})
    expect["d5"] = "unconfirmed"  # accepted asynchronously, never confirmed
    _queue(root, aid["d6"], v1["d6"], commit=True, detail={"superseded_by": 99})
    expect["d6"] = "unconfirmed"  # committed without a write
    _queue(root, aid["d7"], v1["d7"], commit=True, detail={"version": 1})
    write(root, "UPDATE artifacts SET version = 2 WHERE artifact_id = ?", (aid["d7"],))
    expect["d7"] = "unconfirmed"  # the receipt is for an older version
    _queue(root, aid["d8"], _envelope(root, aid["d8"], owner="0" * 64), commit=True,
           detail={"version": 1})
    expect["d8"] = "unconfirmed"  # delivered to a store the route no longer names
    with contextlib.closing(connect(board_path(root), readonly=True)) as db:
        legacy = str(db.execute("SELECT body_hash FROM artifacts WHERE artifact_id = ?",
                                (aid["d9"],)).fetchone()[0])
    _queue(root, aid["d9"], legacy, commit=True)
    expect["d9"] = "receipted"  # a legacy row queued the current body itself
    _queue(root, aid["d10"], v1["d10"], sink="archive", commit=True, detail={"version": 1})
    _queue(root, aid["d10"], v1["d10"])
    expect["d10"] = "receipted"  # a current receipt wins over another pending write
    _queue(root, aid["d11"], v1["d11"], commit=True, detail={"version": 1})
    _queue(root, aid["d11"], v1["d11"], op=outbox.OutboxOp.RETRACT)
    expect["d11"] = "unrouted"  # its only destination is being withdrawn
    oid = _queue(root, aid["d12"], v1["d12"])
    with contextlib.closing(connect(board_path(root))) as db:
        assert outbox.cancel_upsert(db, oid, reason="fixture")
    expect["d12"] = "unrouted"  # a cancelled write
    _queue(root, aid["d13"], v1["d13"], route="retired-route")
    expect["d13"] = "unrouted"  # queued for a route that no longer exists
    expect["d14"] = "unrouted"  # never queued
    expect["d15"] = "unrouted"
    if latest:
        _outcome(root, "dec-15", aid["d15"], "HELD")
        expect["d15"] = "held"  # the run's compile held its delivery
        _outcome(root, "dec-16", aid["d16"], "HELD", run="r0")
        expect["d16"] = "unrouted"  # another run's hold explains nothing here
    else:
        expect["d16"] = "unrouted"
    _queue(root, aid["d17"], v1["d17"], commit=True, detail={"version": 1})
    write(root, "UPDATE artifacts SET status = 'RETRACTED' WHERE artifact_id = ?",
          (aid["d17"],))  # withdrawn: no longer reviewed, so not in the partition
    before = files(root)
    got = _delivery(cli)
    want = {code: sum(1 for v in expect.values() if v == code)
            for code in ("receipted", "queued", "unconfirmed", "held", "unrouted")}
    assert got == want
    counts = cli("review-loss", "--run", "r", "--limit", "0")["counts"]
    assert counts["documents_deliverable"] == 17 and counts["documents_withdrawn"] == 1
    assert files(root) == before
    detail = cli("review-loss", "--run", "r", "--limit", "20")
    actions = {a["reason"]: a for a in detail["actions"]}
    assert actions["delivery_queued"]["next"] == "aitopsy sync --run r"
    assert "support" in " ".join(detail["notes"])
    assert all(isinstance(v, int) for v in counts.values()) and set(counts) == set(COUNTERS)


def test_a_reroute_is_queued_then_receipted(tmp_path, monkeypatch) -> None:
    root = isolate(monkeypatch, tmp_path)
    cli = make_cli(root, mode="none")
    config = root / "config.toml"
    config.write_text(config.read_text() + '\n[[sink.routes]]\nroute_id = "primary"\n'
                      'kind = "sqlite"\ndestination = ' + json.dumps(str(root / "kb2.sqlite"))
                      + '\n[sink.routes.options]\naccept_private = true\n')
    labels = seed(root, {"d0": DELIVERABLE["d0"]}, latest=True)
    aid = labels["d0"]["aid"]
    old = _envelope(root, aid)
    _queue(root, aid, old, commit=True, detail={"version": 1})  # the old default [sink]
    _queue(root, aid, old, op=outbox.OutboxOp.RETRACT)
    new = _envelope(root, aid, route="primary")
    oid = _queue(root, aid, new, route="primary")
    assert _delivery(cli)["queued"] == 1
    with contextlib.closing(connect(board_path(root))) as db:
        claimed = outbox.claim_item(db, oid)
        assert claimed is not None
        outbox.mark_committed(db, oid, detail={"version": 1}, claim_token=claimed.claim_token)
    assert _delivery(cli)["receipted"] == 1


def test_placement_holds_are_proven_only_without_any_outbox_row(tmp_path, monkeypatch) -> None:
    root = isolate(monkeypatch, tmp_path)
    make_cli(root, mode="none")
    seed(root, {"d0": DELIVERABLE["d0"]}, latest=True)
    paths = resolve_paths(state_dir=root / "state", config=root / "config.toml")
    config = load_config(root / "config.toml")
    with contextlib.closing(connect(board_path(root), readonly=True)) as db:
        ledger = DeliveryLedger(db, _store(root, db), config, paths, "r")
        base = {"artifact_id": "ar_fixture", "version": 1, "body_hash": "0" * 64,
                "kind": "knowledge_doc", "bucket": None}
        private = {**base, "privacy_lane": "private"}
        assert ledger.classify({**private, "project_key": None}) == "held"
        assert ledger.classify({**private, "project_key": "__unknown__:st"}) == "held"
        assert ledger.classify({**private, "project_key": PROJECT}) == "unrouted"
        assert ledger.classify({**base, "privacy_lane": "local_only",
                                "project_key": None}) == "unrouted"
        mapped = {**base, "artifact_id": "ar_mm_fixture", "kind": "memory_map",
                  "privacy_lane": "local_only", "project_key": PROJECT, "bucket": "unknown"}
        assert ledger.classify(mapped) == "unrouted"  # the default [sink] accepts it
    routed = root / "routed.toml"
    routed.write_text((root / "config.toml").read_text() + '\n[[sink.routes]]\nroute_id = '
                      '"work"\nkind = "sqlite"\nbuckets = ["general_dev"]\n')
    config = load_config(routed)
    with contextlib.closing(connect(board_path(root), readonly=True)) as db:
        ledger = DeliveryLedger(db, _store(root, db), config, paths, "r")
        assert ledger.classify({**mapped, "bucket": "personal"}) == "held"  # no route takes it


def test_a_real_compile_is_queued_then_receipted_then_unconfirmed(tmp_path,
                                                                  monkeypatch) -> None:
    root = isolate(monkeypatch, tmp_path)
    make_cli(root, mode="work_pull")
    cli = PullCli(root / "state", root / "config.toml")
    home = root / "sources"
    write_session(home, 1, root / "harbor", FACT, "I will keep the tables there.")
    plan = cli("plan-run", "--root", str(home))
    finish(cli, plan["plan_id"], root / "work")
    run = plan["plan_id"]

    def codes() -> dict[str, int]:
        counts = cli("review-loss", "--run", run, "--limit", "0")["counts"]
        assert sum(counts[k] for k in DELIVERY_COUNTERS) == counts["documents_deliverable"]
        assert counts["missing_decision_unexplained"] == counts["decisions_without_document"]
        return {k: v for k, v in counts.items() if k in DELIVERY_COUNTERS and v}

    assert codes() == {"delivery_queued": 1}
    cli("sync", "--run", run)
    assert codes() == {"delivery_receipted": 1}
    with contextlib.closing(connect(root / "state" / "blackboard.sqlite")) as db, immediate(db):
        db.execute("DELETE FROM sink_receipts")
    assert codes() == {"delivery_unconfirmed": 1}
