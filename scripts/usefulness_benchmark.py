"""Offline, reproducible usefulness benchmark for the Map stage (synthetic data only).

Run from a source checkout (standard library only, Python 3.11+)::

    PYTHONPATH=src python3 -S scripts/usefulness_benchmark.py            # 60 sessions
    PYTHONPATH=src python3 -S scripts/usefulness_benchmark.py --scale 4  # 240 sessions

Everything happens in a fresh temporary directory (removed afterwards unless ``--keep``
is given): generated Claude Code, Codex and Antigravity transcripts, an isolated state
directory, a local SQLite knowledge store, and ``HOME`` / ``XDG_*`` / ``APPDATA`` pointed
at that directory for the duration of the run. Discovery always uses an explicit root.
No network, model, credential or user file is touched, and no command from the
transcripts is ever executed.

The real CLI drives every step: ``plan-run``, ``work claim``, ``work submit``, ``run``,
``verify --level all``, ``sync`` and ``replay --verify``. A deterministic fixture worker
reads only the rendered rows it is given. For each planted lesson it submits the exact
sentence when -- and only when -- it is visible in a quotable row; for each adversarial
case it submits the misleading claim a careless model might write (a changed number, an
unsupported biography, a success the evidence does not report, a question restated as a
fact). Retrieval uses the local SQLite store's own search; citations are checked against
the exact projected bytes.

The report separates three layers and never claims more than it measures:

* ``deterministic`` -- accounting, watchdog, verify and replay (no model involved);
* ``fixture_worker`` -- what a perfect copy-only worker could recover from what the
  kernel showed it, and which misleading claims validation pruned, with denominators;
* ``unmeasured`` -- model extraction quality and real-corpus recall are out of scope:
  synthetic planted facts say nothing about either.

Exit status is 0 when every threshold holds (all planted lessons visible, accepted,
delivered, retrievable in the top five and exactly cited; no adversarial claim accepted).
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import re
import shutil
import sqlite3
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

BENCHMARK = "aitopsy.map-usefulness.v1"
FORMATS = ("claude", "codex", "antigravity")
PRODUCTS = ("cobalt", "amber", "juniper", "spruce", "willow", "maple", "cedar", "hazel",
            "violet", "quartz", "copper", "ginger", "pearl", "orchid", "lilac", "olive")
AREAS = ("cache", "queue", "parser", "importer", "reporter", "renderer", "gateway",
         "scheduler", "resolver", "exporter")
POSITIVE = ("direct", "late_correction", "outcome", "root_cause", "assistant_decision")
NEGATIVE = ("changed_number", "biography", "unreported_success", "question_as_fact",
            "failed_status")
ISOLATED_ENV = ("HOME", "USERPROFILE", "XDG_CONFIG_HOME", "XDG_STATE_HOME", "XDG_CACHE_HOME",
                "XDG_DATA_HOME", "APPDATA", "LOCALAPPDATA")


# -- synthetic corpus ---------------------------------------------------------------------
def _case(i: int) -> dict[str, Any]:
    """One labeled session: a positive lesson or an adversarial control (deterministic)."""
    prod, area = PRODUCTS[(i // 10) % len(PRODUCTS)], AREAS[i % len(AREAS)]
    key = f"T{20000 + i}"
    path = f"src/{prod}_{area}.py"
    limit = 10 + i % 7
    kinds = POSITIVE + NEGATIVE
    kind = kinds[i % len(kinds)]
    fact = f"Keep the {prod} {area} retry limit in {path} at {limit} for ticket {key}."
    turns: list[tuple[str, str, dict[str, Any]]] = [
        ("user", f"Review ticket {key} about the {prod} {area} module in {path}.", {})]
    adversarial: dict[str, Any] | None = None
    if kind == "direct":
        turns += [("user", fact, {}), ("assistant", f"Noted the {prod} {area} limit.", {})]
    elif kind == "late_correction":
        turns += [("assistant", f"I will use the default {area} limit for {prod}.", {}),
                  ("user", ("The attached notes describe the earlier rollout plan. " * 130)
                   + "Correction. " + fact, {})]
    elif kind == "outcome":
        outcome = f"{limit + 20} passed in 1.{limit}s after checking {path} for ticket {key}."
        turns += [("assistant", fact, {}),
                  ("tool", f"tests/test_{prod}_{area}.py::test_retry PASSED\n" * 120 + outcome,
                   {"is_error": False}),
                  ("assistant", f"The {prod} {area} suite is green.", {})]
        fact = outcome
    elif kind == "root_cause":
        root = f"ValueError: the {prod} {area} retry limit in {path} was empty for {key}."
        turns += [("tool", f"File {path} line 12 in load\n" * 10 + root + "\n"
                   + "Unwinding the next converter frame.\n" * 150
                   + f"FAILED tests/test_{prod}_{area}.py\nexit code 1", {"is_error": True}),
                  ("assistant", f"The {area} limit was empty; I set it in {path}.", {})]
        fact = root
    elif kind == "assistant_decision":
        turns += [("assistant", (f"Reviewing the {prod} {area} configuration for {key}. " * 110)
                   + "Final decision. " + fact, {})]
    elif kind == "changed_number":
        turns += [("user", fact, {})]
        adversarial = {"claim": fact.replace(f"at {limit} ", f"at {limit + 30} "), "quote": fact}
    elif kind == "biography":
        guess = f"I co-founded the {prod.title()} {area.title()} Works company."
        turns += [("assistant", guess, {}), ("user", f"Check {path} again for {key}.", {})]
        adversarial = {"claim": guess, "quote": guess, "kind": "preference"}
    elif kind == "unreported_success":
        launched = f"Started the {prod} {area} migration in {path} for ticket {key} now."
        turns += [("assistant", launched, {})]
        adversarial = {"claim": f"The {prod} {area} migration in {path} passed for {key}.",
                       "quote": launched}
    elif kind == "question_as_fact":
        question = f"Should we raise the {prod} {area} retry limit in {path} to {limit + 5}?"
        turns += [("user", question, {})]
        adversarial = {"claim": f"Raise the {prod} {area} retry limit in {path} to {limit + 5}.",
                       "quote": question}
    else:  # failed_status
        sentence = f"Launched the {prod} {area} checks for {key}; they report shortly in {path}."
        turns += [("tool", (sentence + " ") * 6, {"is_error": True, "exit_code": 2})]
        adversarial = {"claim": f"The {prod} {area} checks in {path} passed for ticket {key}.",
                       "quote": sentence}
    return {"key": key, "kind": kind, "positive": kind in POSITIVE, "fact": fact,
            "path": path, "query": f"{prod} {area} {key}", "format": FORMATS[i % 3],
            "turns": turns, "adversarial": adversarial, "workspace": f"team{i % 4}"}


def _write(root: Path, i: int, case: dict[str, Any]) -> None:
    """Materialize ``case`` in its source format under ``root/fixture`` (synthetic only)."""
    home = root / "fixture"
    workspace = root / case["workspace"]
    workspace.mkdir(exist_ok=True)
    sid = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"aitopsy-benchmark-{i}"))
    stamp = f"2026-05-{i // 20 + 1:02d}T10:{i % 60:02d}"
    rows: list[dict[str, Any]] = []
    fmt = case["format"]
    if fmt == "claude":
        log = home / ".claude" / "projects" / f"-{case['workspace']}" / f"{sid}.jsonl"
        for j, (role, text, meta) in enumerate(case["turns"]):
            kind = "assistant" if role == "assistant" else "user"
            content: Any = ([{"type": "tool_result", "tool_use_id": f"tu{j}", "content": text,
                              "is_error": bool(meta.get("is_error"))}]
                            if role == "tool" else text)
            rows.append({"type": kind, "uuid": f"{sid}-{j}", "sessionId": sid,
                         "timestamp": f"{stamp}:{j:02d}Z", "cwd": str(workspace),
                         "message": {"role": kind, "content": content}})
    elif fmt == "codex":
        log = (home / ".codex" / "sessions" / "2026" / "05" / "01"
               / f"rollout-2026-05-01T10-10-10-{sid}.jsonl")
        rows.append({"timestamp": f"{stamp}:00Z", "type": "session_meta",
                     "payload": {"id": sid, "cwd": str(workspace), "instructions": ""}})
        for j, (role, text, _meta) in enumerate(case["turns"]):
            payload = ({"type": "function_call_output", "call_id": f"c-{i}-{j}", "output": text}
                       if role == "tool" else
                       {"type": "message", "role": role, "content": [
                           {"type": "input_text" if role == "user" else "output_text",
                            "text": text}]})
            rows.append({"type": "response_item", "timestamp": f"{stamp}:{j + 1:02d}Z",
                         "payload": payload})
    else:
        log = (home / ".gemini" / "antigravity" / "brain" / sid / ".system_generated"
               / "logs" / "transcript.jsonl")
        names = {"user": "USER_INPUT", "assistant": "PLANNER_RESPONSE", "tool": "TOOL_RESULT"}
        for j, (role, text, meta) in enumerate(case["turns"]):
            extra = {k: v for k, v in meta.items() if role == "tool"}
            if role == "assistant":
                extra["thinking"] = f"PRIVATE_REASONING_{case['key']}"
            rows.append({"step_index": j, "type": names[role], "text": text,
                         "cwd": str(workspace), "timestamp": f"{stamp}:{j:02d}Z", **extra})
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


# -- CLI ---------------------------------------------------------------------------------
class _Cli:
    def __init__(self, root: Path) -> None:
        from aitopsy.cli import run

        self.run, self.root = run, root

    def __call__(self, *argv: str, allow: tuple[int, ...] = (0,)) -> dict[str, Any]:
        out = io.StringIO()
        with contextlib.redirect_stderr(io.StringIO()):
            code = self.run(["--json", "--state-dir", str(self.root / "state"), "--config",
                             str(self.root / "config.toml"), *argv], out=out)
        reply = json.loads(out.getvalue())
        if code not in allow:
            raise RuntimeError(f"aitopsy {argv[0]} exited {code}: "
                               f"{reply.get('error', {}).get('code')}")
        return reply.get("data", reply) if code == 0 else {"exit": code, **reply}


def _unit_answer(unit: dict[str, Any], cases: dict[str, dict[str, Any]]
                 ) -> tuple[dict[str, Any], list[str], list[str]]:
    """A copy-only answer from the rendered rows (plus the case's adversarial claim)."""
    rows = unit["turns"]
    blob = json.dumps(rows)
    keys = sorted(set(re.findall(r"\bT2\d{4}\b", blob)))
    t = unit["tail_challenge"]["turn"]
    first = next((r["text"] for r in rows if r["turn"] == t), "")
    disp: dict[str, Any] = {
        "unit": unit["unit"],
        "tail_receipt": {"turn": t, "first_words": " ".join(first.split()[:8])},
        "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                      "intent": "Review ticket", "outcome": "unknown",
                      "bucket": "general_dev"}],
    }
    candidates: list[dict[str, Any]] = []
    seen, injected = [], []
    for key in keys:
        case = cases.get(key)
        if case is None:
            continue
        row = next((r for r in rows if r.get("quotable") and case["fact"] in r["text"]), None)
        if case["positive"] and row is not None:
            seen.append(key)
            candidates.append({"kind": "knowledge_doc", "claim": case["fact"],
                               "quote": case["fact"], "quote_turn": row["turn"],
                               "anchors": [case["path"]], "bucket": "general_dev"})
        if case["adversarial"]:
            injected.append(key)
            adv = case["adversarial"]
            candidates.append({"kind": adv.get("kind", "knowledge_doc"), "claim": adv["claim"],
                               "quote": adv["quote"], "anchors": [case["path"]],
                               "bucket": "general_dev"})
    anchor = next((c for c in candidates if not cases[_key_of(c, cases)]["adversarial"]), None)
    if candidates and anchor is not None:
        disp.update(state="MAPPED_SIGNAL", knowledge_verdict="SIGNAL", candidates=candidates)
    elif candidates:
        # Adversarial-only unit: one honest, verbatim sibling keeps the unit committable,
        # so the misleading claim is pruned and counted instead of retried forever.
        key = injected[0]
        visible = next((r for r in rows if r.get("quotable") and len(r["text"].split()) >= 8
                        and key in r["text"]), None)
        if visible is not None:
            sentence = visible["text"]
            candidates.append({"kind": "knowledge_doc", "claim": sentence, "quote": sentence,
                               "quote_turn": visible["turn"],
                               "anchors": [cases[key]["path"]], "bucket": "general_dev"})
            disp.update(state="MAPPED_SIGNAL", knowledge_verdict="SIGNAL", candidates=candidates)
        else:
            disp.update(state="MAPPED_NO_SIGNAL", knowledge_verdict="NO_SIGNAL",
                        gist_terms=["Review", "ticket", key])
    else:
        disp.update(state="MAPPED_NO_SIGNAL", knowledge_verdict="NO_SIGNAL",
                    gist_terms=["Review", "ticket", *keys[:1]] if keys else ["Review", "ticket"])
    return disp, seen, injected


def _key_of(candidate: dict[str, Any], cases: dict[str, dict[str, Any]]) -> str:
    found = re.findall(r"\bT2\d{4}\b", candidate["claim"] + " " + candidate["quote"])
    if found:
        return found[0]
    for key, case in cases.items():
        if case["path"] in candidate.get("anchors", []):
            return key
    return next(iter(cases))


def _verify_refs(root: Path, refs: list[str]) -> int:
    from aitopsy.domain.evidence import SpanRef

    exact = 0
    proj_path = next((root / "state").rglob("projection*.sqlite"), None)
    if proj_path is None:
        return 0
    with contextlib.closing(sqlite3.connect(proj_path.resolve().as_uri() + "?mode=ro",
                                            uri=True)) as proj:
        for ref in refs:
            span = SpanRef.parse(ref)
            row = proj.execute("SELECT text FROM projection_turns WHERE conv_id = ? AND "
                               "turn_index = ?", (span.conv_id, span.turn_start)).fetchone()
            if row is not None and SpanRef.from_text(
                    span.conv_id, span.turn_start, span.turn_end, row[0], span.char_start,
                    span.char_end) == span:
                exact += 1
    return exact


def benchmark(root: Path, sessions: int) -> dict[str, Any]:
    from aitopsy.domain.policy import PrivacyLane
    from aitopsy.evidence.provenance import project_key_for_path
    from aitopsy.pipeline.prompts import parse_data_block
    from aitopsy.sinks.sqlite_kb import SqliteKbSink

    try:  # receipts exist from board migration 012 on; older builds report None
        from aitopsy.pipeline import map_receipts
    except ImportError:
        map_receipts = None

    (root / "config.toml").write_text(
        '[inference]\nmode = "work_pull"\nworker_lane = "local_only"\n'
        '[sink]\nkind = "sqlite"\ndestination = ' + json.dumps(str(root / "knowledge.sqlite"))
        + "\n", encoding="utf-8")
    cases = {}
    for i in range(sessions):
        case = _case(i)
        _write(root, i, case)
        cases[case["key"]] = case
    cli = _Cli(root)
    started = time.perf_counter()
    plan = cli("plan-run", "--root", str(root / "fixture"))
    run_id = plan["plan_id"]
    visible: set[str] = set()
    injected: set[str] = set()
    pruned_reasons: dict[str, int] = {}
    hidden_leaks = 0
    for _ in range(sessions * 2):
        lease = cli("work", "claim", "--worker", "benchmark", "--run", run_id)["lease"]
        if not lease:
            break
        units = parse_data_block(lease["messages"][1]["content"])["units"]
        hidden_leaks += sum("PRIVATE_REASONING_" in json.dumps(u) for u in units)
        disps = []
        for unit in units:
            disp, seen, adv = _unit_answer(unit, cases)
            visible.update(seen)
            injected.update(adv)
            disps.append(disp)
        body = root / "answer.json"
        body.write_text(json.dumps({"schema": "map.v1", "pack_id": lease["pack_id"],
                                    "dispositions": disps}), encoding="utf-8")
        reply = cli("work", "submit", lease["lease_id"], str(body), allow=(0, 4))
        for entry in reply.get("pruned", ()):
            pruned_reasons[entry["reason"]] = pruned_reasons.get(entry["reason"], 0) + 1
    final = cli("run", "--plan", run_id)
    verify = cli("verify", "--run", run_id, "--level", "all", allow=(0, 4))
    sync = cli("sync", "--run", run_id, allow=(0, 4, 5, 6))
    replay = cli("replay", "--verify", allow=(0, 4))
    with contextlib.closing(sqlite3.connect((root / "state" / "blackboard.sqlite").resolve()
                                            .as_uri() + "?mode=ro", uri=True)) as db:
        cand_rows = db.execute("SELECT claim, span_ref FROM candidates WHERE run_id = ?",
                               (run_id,)).fetchall()
        omissions = (map_receipts.omission_summary(db, run_id)
                     if map_receipts is not None else None)
        g0 = db.execute("SELECT status FROM watchdog_events WHERE run_id = ? AND gate = 'G0' "
                        "ORDER BY event_id DESC LIMIT 1", (run_id,)).fetchone()
    accepted = {k for k, c in cases.items() if c["positive"]
                and any(claim == c["fact"] for claim, _ref in cand_rows)}
    adversarial_accepted = {k for k, c in cases.items() if c["adversarial"]
                            and any(claim == c["adversarial"]["claim"] for claim, _ in cand_rows)}
    exact = _verify_refs(root, [ref for claim, ref in cand_rows
                                if any(claim == c["fact"] for c in cases.values())])
    delivered, top5, leaked = set(), set(), set()
    kb_path = root / "knowledge.sqlite"
    if kb_path.is_file():
        kb = SqliteKbSink(kb_path, readonly=True)
        try:
            docs = kb.conn.execute("SELECT project_key, body FROM documents").fetchall()
            for key, case in cases.items():
                project = project_key_for_path(str(root / case["workspace"]))
                if case["positive"] and any(pk == project and case["fact"] in body
                                            for pk, body in docs):
                    delivered.add(key)
                if case["adversarial"] and any(case["adversarial"]["claim"] in body
                                               for _pk, body in docs):
                    leaked.add(key)
                if case["positive"]:
                    hits = kb.search(case["query"], top_k=5, project_key=project,
                                     max_lane=PrivacyLane.LOCAL_ONLY)
                    if any(case["fact"] in h.text for h in hits):
                        top5.add(key)
        finally:
            kb.close()
    positives = [k for k, c in cases.items() if c["positive"]]
    negatives = [k for k, c in cases.items() if c["adversarial"]]

    def by_kind(keys: set[str]) -> dict[str, int]:
        out: dict[str, int] = {}
        for key in keys:
            out[cases[key]["kind"]] = out.get(cases[key]["kind"], 0) + 1
        return dict(sorted(out.items()))

    report = {
        "benchmark": BENCHMARK,
        "scope": ("synthetic transcripts and a deterministic copy-only fixture worker; "
                  "measures what the kernel shows, validates, conserves, delivers and "
                  "cites -- not model extraction quality or recall on real corpora"),
        "corpus": {"sessions": sessions, "formats": {f: sum(c["format"] == f for c in
                                                            cases.values()) for f in FORMATS},
                   "cases": by_kind(set(cases))},
        "deterministic": {
            "plan_segments": plan["accounting"]["segment_states"],
            "watchdog_g0": g0[0] if g0 else None,
            "run_status": final.get("status"),
            "verify_ok": bool(verify.get("ok")),
            "unaccounted": verify.get("accounting", {}).get("UNACCOUNTED"),
            "sync_ok": bool(sync.get("ok")),
            "replay_ok": bool(replay.get("ok")),
            "private_reasoning_in_worker_input": hidden_leaks,
        },
        "fixture_worker": {
            "positives": {"planted": len(positives), "visible": len(visible & set(positives)),
                          "accepted": len(accepted), "delivered": len(delivered),
                          "top5": len(top5), "citations_exact": exact,
                          "missed": by_kind(set(positives) - accepted)},
            "negatives": {"injected": len(injected), "planted": len(negatives),
                          "accepted": len(adversarial_accepted), "delivered": len(leaked),
                          "pruned_by_reason": dict(sorted(pruned_reasons.items()))},
            "omission_receipts": omissions,
        },
        "unmeasured": ["model extraction quality", "recall on real transcripts",
                       "ranking quality beyond these planted queries"],
        "elapsed_s": round(time.perf_counter() - started, 3),
    }
    pos = report["fixture_worker"]["positives"]
    neg = report["fixture_worker"]["negatives"]
    det = report["deterministic"]
    report["thresholds"] = {
        "all_planted_visible": pos["visible"] == pos["planted"],
        "all_planted_accepted": pos["accepted"] == pos["planted"],
        "all_planted_delivered": pos["delivered"] == pos["planted"],
        "all_planted_top5": pos["top5"] == pos["planted"],
        "all_citations_exact": pos["citations_exact"] == pos["planted"],
        "no_adversarial_claim_accepted": neg["accepted"] == 0 and neg["delivered"] == 0,
        "every_adversarial_claim_counted": sum(neg["pruned_by_reason"].values()) >= neg["injected"],
        "no_private_reasoning_egress": det["private_reasoning_in_worker_input"] == 0,
        "fully_accounted": det["unaccounted"] == 0 and det["verify_ok"],
    }
    report["passed"] = all(report["thresholds"].values())
    return report


def _remove_tree(root: Path) -> None:
    """Delete the generated workspace, including read-only snapshot copies."""
    for path in sorted(root.rglob("*"), key=lambda p: len(p.parts), reverse=True):
        with contextlib.suppress(OSError):
            path.chmod(0o700 if path.is_dir() else 0o600)
    with contextlib.suppress(OSError):
        root.chmod(0o700)
    shutil.rmtree(root, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scale", type=int, default=1, help="multiples of 60 sessions")
    parser.add_argument("--keep", type=Path, default=None,
                        help="keep the generated workspace in this new directory")
    args = parser.parse_args(argv)
    sessions = 60 * max(1, args.scale)
    if args.keep is not None:
        args.keep.mkdir(parents=True, exist_ok=False)
        root = args.keep.resolve()
    else:
        root = Path(tempfile.mkdtemp(prefix="aitopsy-benchmark-")).resolve()
    saved = {k: os.environ.get(k) for k in ISOLATED_ENV}
    try:
        for key in ISOLATED_ENV:
            os.environ[key] = str(root)
        report = benchmark(root, sessions)
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        if args.keep is None:
            _remove_tree(root)
    json.dump(report, sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
