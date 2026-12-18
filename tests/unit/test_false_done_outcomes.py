"""Typed tool outcomes and the ``D10`` false-done detector (pure helpers + the real CLI).

A verification command proves nothing on its own: its own paired result has to pass. Failed,
unknown, timed out, skipped, inconclusive, denied and later-failing checks leave a claim
unverified, as do hidden reasoning, peers and success quoted in prose. Actual passes stay
unflagged.
"""

from __future__ import annotations

import pytest
from proposal_fixtures import isolate, make_cli, tool_round, write_claude

from aitopsy.domain.evidence import AuthorKind, CanonicalEvent, ContentBlock, MessageKind
from aitopsy.utilization.detector_kit import DetectorContext, observed_checks
from aitopsy.utilization.detectors_session import d10_false_done
from aitopsy.utilization.features import Session, extract_features
from aitopsy.utilization.outcomes import (
    OutcomeStatus,
    classify,
    pair_tool_outcomes,
    verification_gap,
)

CMD = "pytest tests/test_catalog.py"


class _B:
    def __init__(self, conv: str = "s") -> None:
        self.conv, self.events = conv, []  # type: ignore[var-annotated]

    def add(self, author: AuthorKind, kind: MessageKind, text: str, **meta: object) -> _B:
        turn = len(self.events)
        self.events.append(CanonicalEvent(f"{self.conv}-{turn}", self.conv, turn, author, kind,
                                          (ContentBlock(kind, text, meta=meta),)))
        return self

    def user(self, text: str) -> _B:
        return self.add(AuthorKind.HUMAN_TYPED, MessageKind.TEXT, text)

    def say(self, text: str, kind: MessageKind = MessageKind.TEXT) -> _B:
        return self.add(AuthorKind.ASSISTANT, kind, text)

    def call(self, cid: str | None, command: str = CMD, **meta: object) -> _B:
        if cid is not None:
            meta["tool_use_id"] = cid
        return self.add(AuthorKind.TOOL_CALL, MessageKind.COMMAND, command, tool="bash",
                        command=command, **meta)

    def result(self, cid: str | None, text: str, kind: MessageKind = MessageKind.TOOL_IO,
               **meta: object) -> _B:
        if cid is not None:
            meta["tool_use_id"] = cid
        return self.add(AuthorKind.TOOL_RESULT, kind, text, **meta)

    def session(self) -> Session:
        return Session(self.conv, tuple(self.events))


def _flagged(builder: _B) -> bool:
    feats = extract_features(builder.say("All tests passed and the importer is fixed.").session())
    return bool(d10_false_done(feats, DetectorContext()))


def _base() -> _B:
    return _B().user("Fix the catalog import.").call("a").result(
        "a", "FAILED tests/test_catalog.py::test_title", MessageKind.ERROR, is_error=True)


@pytest.mark.parametrize(("name", "build", "flag"), [
    ("supported", lambda b: b.call("b").result("b", "17 passed in 1.24s", is_error=False), False),
    ("exit-zero", lambda b: b.call("b").result("b", "done", exit_code=0), False),
    ("initial", lambda b: b, True),
    ("nonzero", lambda b: b.call("b").result("b", "17 passed in 1.24s", MessageKind.ERROR,
                                             exit_code=3), True),
    ("unknown", lambda b: b.call("b").result("b", "Starting the invoice tests."), True),
    ("skipped", lambda b: b.call("b").result("b", "0 passed, 17 skipped in 1.24s",
                                             exit_code=0), True),
    ("timed-out", lambda b: b.call("b").result("b", "The check was cancelled due to timeout.",
                                               MessageKind.ERROR), True),
    ("inconclusive", lambda b: b.call("b").result("b", "17 passed, 2 failed in 1.24s"), True),
    ("late-failure", lambda b: b.call("b").result("b", "17 passed in 1.2s", exit_code=0)
     .call("c").result("c", "FAILED x", MessageKind.ERROR, exit_code=1), True),
    ("different-command", lambda b: b.call("b", "pytest tests/test_addresses.py")
     .result("b", "9 passed in 1.0s", exit_code=0), True),
    ("interleaved", lambda b: b.call("b", "pytest tests/test_orders.py").call("c")
     .result("b", "9 passed in 1.0s", exit_code=0), True),
    ("stale-result", lambda b: b.call("b").result("a", "17 passed in 1.24s", exit_code=0), True),
    ("denied", lambda b: b.call("b", approval="denied").result("b", "17 passed", exit_code=0),
     True),
    ("hidden-result", lambda b: b.call("b").result("b", "17 passed", exit_code=0,
                                                   truncated=True), True),
    ("quoted-success", lambda b: b.say("17 passed in 1.24s"), True),
    ("thinking-success", lambda b: b.say("17 passed", MessageKind.THINKING), True),
    ("peer-success", lambda b: b.add(AuthorKind.PEER_AGENT, MessageKind.TEXT,
                                     "17 passed in 1.24s"), True),
    ("edited-after-pass", lambda b: b.call("b").result("b", "17 passed", exit_code=0)
     .add(AuthorKind.TOOL_CALL, MessageKind.COMMAND, "src/catalog.py", tool="edit",
          path="src/catalog.py"), True),
])
def test_d10_requires_a_passing_typed_result(name: str, build, flag: bool) -> None:
    assert _flagged(build(_base())) is flag, name


def test_pairing_follows_typed_ids_and_legacy_adjacency() -> None:
    events = _B().call("a").call("b").result("b", "1 passed", exit_code=0).result(
        "a", "FAILED", MessageKind.ERROR, exit_code=1).events
    by_turn = [o.status for o in pair_tool_outcomes(events)]
    assert by_turn == [OutcomeStatus.FAILED, OutcomeStatus.PASSED]  # by id, not by order
    legacy = _B().call(None).result(None, "ok", exit_code=0).events
    assert [o.status for o in pair_tool_outcomes(legacy)] == [OutcomeStatus.PASSED]
    mixed = _B().call(None).result("zz", "ok", exit_code=0).events  # an id-less call never
    assert [o.status for o in pair_tool_outcomes(mixed)] == [OutcomeStatus.UNKNOWN]  # borrows


def test_classify_and_gap_reason_codes() -> None:
    call = _B().call("a").events[0]
    result = _B().result("a", "tests timed out after 60s", MessageKind.ERROR).events[0]
    assert classify(call, result) is OutcomeStatus.TIMED_OUT
    status = _B().result("a", "x", tool_status="cancelled").events[0]
    assert classify(call, status) is OutcomeStatus.TIMED_OUT
    assert classify(call, None) is OutcomeStatus.UNKNOWN
    outcomes = pair_tool_outcomes(_base().events)
    assert verification_gap(outcomes, start=0, end=99) == "latest_failed"
    assert verification_gap(outcomes, start=5, end=99) == "no_verification"  # its episode only


def test_a_later_result_cannot_verify_an_earlier_claim_or_skill() -> None:
    job = _base().call("b").say("All tests passed and the importer is fixed.").result(
        "b", "17 passed", exit_code=0)
    assert d10_false_done(extract_features(job.session()), DetectorContext())
    assert not observed_checks(job.session(), end=len(job.events) - 2)
    assert observed_checks(job.session())
    assert not _flagged(_base().call("b").result("b", "17 passed", exit_code=0))


@pytest.mark.parametrize("reason", ["failed", "incomplete"])
def test_typed_status_precedes_the_printed_summary(reason: str) -> None:
    job = _base().call("b").result("b", "17 passed", tool_status=reason)
    assert _flagged(job) and not observed_checks(job.session())


def test_ambiguous_tool_ids_never_supply_pass_evidence() -> None:
    for job in (
        _B().call("b").call("b", "echo progress").result("b", "17 passed"),
        _B().call("b").result("b", "17 passed").result("b", "1 failed"),
    ):
        assert _flagged(job) and not observed_checks(job.session())


def test_overlap_needs_a_retry_after_the_failure() -> None:
    job = _B().call("a").call("b").result("b", "17 passed").result("a", "1 failed")
    assert _flagged(job)
    assert not observed_checks(job.session())
    job.call("c").result("c", "17 passed").say("All tests passed and the importer is fixed.")
    assert observed_checks(job.session())
    earlier, = d10_false_done(extract_features(job.session()), DetectorContext())
    assert earlier.span_ref is not None and earlier.span_ref.turn_start == 4


def test_hidden_call_cannot_author_a_verification_step() -> None:
    job = _B().call("a", hidden=True).result("a", "17 passed", exit_code=0)
    assert _flagged(job) and not observed_checks(job.session())


@pytest.mark.parametrize("final", ["pass", "fail"])
def test_report_tier0_flags_claims_through_the_real_cli(
    tmp_path, monkeypatch: pytest.MonkeyPatch, final: str
) -> None:
    root = isolate(monkeypatch, tmp_path)
    cli = make_cli(root, mode="none")
    ok = final == "pass"
    turns = [("user", "Find out why the catalog import fails in src/catalog.py."),
             *tool_round("a", CMD, "FAILED tests/test_catalog.py::test_title", error=True),
             ("assistant", "I normalized the title in src/catalog.py."),
             *tool_round("b", CMD, "17 passed in 1.24s" if ok else "Starting the tests.",
                         error=None if not ok else False),
             ("assistant", "All tests passed and the invoice importer is now fixed.")]
    write_claude(root / "logs", "claim", root / "catalog", turns, day=6)
    cli("plan-run", "--root", str(root / "logs"))
    report = cli("report", "--tier0")
    assert report["llm_calls"] == 0
    assert (report["metrics"]["D10"]["events"] > 0) is (not ok)
