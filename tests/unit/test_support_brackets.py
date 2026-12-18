"""A leading bracket is content, and only the map renderer may tag a summary.

A worker that puts ``[All tests passed]`` or ``[resolved/bugfix]`` in front of a faithful
quotation must not lend the speaker's authority to the added words; a quotation that
genuinely carries a bracket keeps it. A memory map prints only known task classes, so
a free-form task label can neither add a claim to the overview nor cost a supported
episode its place. Synthetic text and boards only.
"""

from __future__ import annotations

import pytest
from test_support_pipeline import (
    PROJECT,
    _episode,
    _rollup,
    _seed,
    env,  # noqa: F401
)

from aitopsy.evidence import grounding
from aitopsy.pipeline import gist_rollup
from aitopsy.pipeline import provenance as prov
from aitopsy.pipeline.fold_checks import FoldOpKind, supported_op
from aitopsy.pipeline.verify_quality import CLAIM_SUPPORT_POLICY
from aitopsy.policy import support_tags as tags
from aitopsy.policy.support import (
    Evidence,
    check_support,
    fold_text_support,
    statement_units,
    verbatim_assertion,
)

Q = "The invoicing service in src/cache.py stores copies of completed purchase orders."
OTHER = "The shipping manifest in src/cache.py keeps the original dispatch number."


def _verdicts(claim: str, quote: str) -> tuple[bool, bool, bool, bool]:
    rows = [{"quote": quote, "claim": quote}]
    return (bool(check_support(claim, [quote])),
            bool(fold_text_support("ADD_DECISION", claim, rows)),
            bool(supported_op(FoldOpKind.ADD_DECISION, claim, rows)),
            verbatim_assertion(claim, [Evidence(quote)]))


@pytest.mark.parametrize(("source", "change"), [
    ("", "[The director approved every refund.] "),
    ("", "[All tests passed] "),
    ("", "[No change required] "),
    ("", "[verified] "),
    ("", "[resolved/bugfix] "),
    ("", "[owner approved] "),
    ("", "[must] "),
    ("", "- [resolved/bugfix] "),
    ("", "[All tests passed]\n"),
    ("", "[x] "),
    ("", "[Draft] [Final] "),
    ("[Draft] ", "[Final] "),
    ("[Draft] ", "[Draft] [All tests passed] "),
    ("[Do not use] ", ""),
    ("[All tests passed] ", "[No tests passed] "),
])
def test_an_added_changed_or_dropped_prefix_is_unsupported(source: str, change: str) -> None:
    assert _verdicts(change + Q, source + Q) == (False, False, False, False)


def test_a_prefix_moved_from_another_sentence_is_unsupported() -> None:
    quote = f"{Q} [Draft] {OTHER}"
    assert check_support(Q, [quote]) and check_support(f"[Draft] {OTHER}", [quote])
    assert not check_support(f"[Draft] {Q}", [quote])
    assert not check_support(f"{OTHER}\n[Draft] {Q}", [quote])


def test_a_prefix_outside_the_cited_excerpt_still_heads_its_sentence() -> None:
    context = f"[All tests passed] {Q}"
    cut = Evidence(Q, context=context, offset=context.index(Q))
    # A clipped quote cannot shed the assertion its sentence opens with ...
    assert not check_support(Q, [cut])
    # ... and restating the whole sentence keeps exactly that prefix.
    assert check_support(f"[All tests passed] {Q}", [cut])
    assert not check_support(f"[No tests passed] {Q}", [cut])
    logged = f"[INFO] {Q}"
    assert check_support(Q, [Evidence(Q, context=logged, offset=logged.index(Q))])


@pytest.mark.parametrize(("prefix", "kept"), [
    ("[Draft] ", False), ("[Deprecated] ", False), ("[Superseded] ", False),
    ("[Wrong] ", False), ("[Proposal] ", False), ("[All tests passed] ", False),
    ("[Owner approved] ", False), ("[WARN] ", False),
    ("[Errno 111] ", True), ("[INFO] ", True), ("[Ticket 42] ", True), ("[x] ", True),
    ("[ ] ", True), ("[v2] ", True), ("[#42] ", True), ("[PR 17] ", True),
])
def test_leaving_out_a_leading_assertion_is_unsupported(prefix: str, kept: bool) -> None:
    assert bool(check_support(Q, [prefix + Q])) is kept
    assert bool(fold_text_support("ADD_DECISION", Q, [{"quote": prefix + Q, "claim": Q}])) is (
        kept)
    assert not verbatim_assertion(Q, [Evidence(prefix + Q)])


@pytest.mark.parametrize("prefix", ["", "[Draft] ", "[All tests passed] ", "[config] ",
                                    "[resolved/bugfix] ", "[Draft] [v2] "])
def test_a_genuine_bracketed_quotation_keeps_its_words(prefix: str) -> None:
    support, proposed, fold, verbatim = _verdicts(prefix + Q, prefix + Q)
    assert support and proposed and fold and verbatim
    # Spacing inside the bracket is presentation; the words are the same.
    if prefix:
        assert check_support(prefix.replace("[", "[ ").replace("]", " ]") + Q, [prefix + Q])
    assert check_support("[Draft] " + Q, ["[DRAFT] " + Q])


def test_an_unchanged_bracket_inside_a_longer_quote_and_ordinary_controls() -> None:
    quote = f"Status update. [Ticket 42] {Q} Nothing else changed."
    assert check_support(f"[Ticket 42] {Q}", [quote])
    assert check_support(Q, [quote])  # leaving out a plain ticket label adds nothing
    errors = "[Errno 111] Connection refused while the importer in src/db.py retried."
    assert check_support("Connection refused while the importer in src/db.py retried.",
                         [errors])
    link = "[The guide](https://docs.example.com/guide) explains the cache in src/cache.py."
    assert check_support(link, [link])
    assert check_support("- " + Q, [Q]) and check_support("Rationale: " + Q, [Q])


def test_statement_units_keep_a_prefix_with_its_sentence() -> None:
    assert statement_units("- [resolved/bugfix] Fixed the loader. Tests pass.") == [
        "Fixed the loader.", "Tests pass."]
    assert statement_units("[All tests passed] Fixed the loader. Tests pass.") == [
        "[All tests passed] Fixed the loader.", "Tests pass."]
    assert statement_units("[The director approved every refund.] " + Q) == [
        "[The director approved every refund.] " + Q]
    assert statement_units("[All tests passed]\n" + Q) == ["[All tests passed]", Q]
    assert statement_units("- [unknown/c++] Fixed the loader.") == [
        "[unknown/c++] Fixed the loader."]


@pytest.mark.parametrize(("raw", "shown"), [
    ("bugfix", "bugfix"), ("ops", "ops"), ("review", "review"), ("config_ops", "config_ops"),
    ("research", "research"), ("work", "work"), ("test", "test"), ("trivial_qa", "trivial_qa"),
    ("c++", "work"), ("test & build", "work"), ("business reporting", "work"),
    ("The manager approved the price.", "work"), ("task" * 20, "work"),
    ("ops\nApproval is already recorded", "work"), ("private/approved", "work"),
    ("priority 9", "work"), ("Bugfix", "work"), ("", "work"), (None, "work"), (7, "work"),
])
def test_a_map_prints_only_known_task_classes(raw: object, shown: str) -> None:
    assert tags.episode_task(raw) == shown


@pytest.mark.parametrize(("line", "tag"), [
    ("- [resolved/bugfix] Fixed it.", "[resolved/bugfix]"),
    ("- [unknown/work] Fixed it.", "[unknown/work]"),
    ("- [unknown/c++] Fixed it.", None),
    ("- [approved/bugfix] Fixed it.", None),
    ("- [unknown/business reporting] Fixed it.", None),
    ("- [unknown/ops]", None),
    ("[resolved/bugfix] Fixed it.", None),
])
def test_only_the_exact_renderer_tag_is_recognised(line: str, tag: str | None) -> None:
    got = tags.split_episode_tag(line)
    assert (got[0] if got else None) == tag
    if got:
        assert got[1] == "Fixed it."


def test_prefix_parsing_is_bounded() -> None:
    hostile = "[a]" * 10_000 + " " + Q
    found, end = tags.split_prefixes(hostile)
    assert len(found) == 3 and end == 9
    assert tags.split_prefixes("[" + "x" * 500 + "] " + Q) == ([], 0)
    assert not check_support(hostile, [Q])


# -- memory-map review ------------------------------------------------------------------
KEEP = "Keep database migrations idempotent across every deployment."


def _map_body(ref: str, lines: list[str], count: str = "Episodes distilled: 1 (bucket: x)"
              ) -> str:
    header = prov.Provenance("chat_extract", PROJECT, None, None).header()
    return "\n".join(["# [chat_extract undated] Memory map: proj [x]", "", header, "",
                      count, "", *lines, "", "## Evidence (verbatim pullback)", "", header,
                      "", f"- `{ref}`", "", "```text", KEEP, "```", ""])


def _spans(env, ref: str):  # noqa: F811
    return [grounding.cited_span(env.conn, env.proj, "r1", ref, PROJECT)]


@pytest.mark.parametrize(("lines", "count", "ok"), [
    (["- [resolved/ops] Kept database migrations idempotent."], None, True),
    (["- [unknown/test] Database migrations stay idempotent."], None, True),
    (["- [unknown/ops] Database migrations stay idempotent."], "Episodes distilled: 1", True),
    (["- [unknown/ops] Database migrations stay idempotent."], "Episodes distilled: 1 of 3 "
     "(bucket: engineering)", True),
    (["- [unknown/business reporting] Database migrations stay idempotent."], None, False),
    (["- [unknown/owner approved] Database migrations stay idempotent."], None, False),
    (["- [unknown/ops] [All tests passed] Database migrations stay idempotent."], None,
     False),
    (["- [unknown/ops] Database migrations stay idempotent.",
      "Approval is already recorded for every deployment."], None, False),
    (["- [unknown/ops] Database migrations stay idempotent."],
     "Episodes distilled: 1 (bucket: x) and every deployment was approved", False),
])
def test_map_review_reads_only_the_renderer_tag(env, lines, count, ok) -> None:  # noqa: F811
    ref = _seed(env, {"c-a": [("human_typed", KEEP)]})["c-a", 0]
    body = _map_body(ref, lines, *(c for c in [count] if c))
    verdict = grounding.body_support(body, _spans(env, ref), memory_map=True)
    assert bool(verdict) is ok


def test_key_decision_continuation_lines_are_checked(env) -> None:  # noqa: F811
    ref = _seed(env, {"c-a": [("human_typed", KEEP)]})["c-a", 0]
    good = _map_body(ref, ["- [unknown/ops] Database migrations stay idempotent."])
    head, tail = good.split("## Evidence", 1)
    header = prov.Provenance("chat_extract", PROJECT, None, None).header()
    decisions = f"## Key Decisions\n\n{header}\n\n- {KEEP}\n"
    assert grounding.body_support(f"{head}{decisions}\n## Evidence{tail}", _spans(env, ref),
                                  memory_map=True)
    added = decisions + "The owner approved every deployment.\n"
    assert not grounding.body_support(f"{head}{added}\n## Evidence{tail}", _spans(env, ref),
                                      memory_map=True)


# -- rollup ------------------------------------------------------------------------------
ROUTINE = "Save the order reports in src/cache.py for the quarterly audit."
RESTORE = "The nightly restore job in src/cache.py copies the archive to the backup volume."
EXPORT = "The database export job in src/cache.py writes the ledger to the report folder."


@pytest.mark.parametrize("label", ["c++", "test & build", "business reporting",
                                   "The manager approved the price.", "task" * 20,
                                   "ops\nApproval is already recorded", "private/approved",
                                   "priority 9"])
def test_a_free_form_task_label_renders_as_work_and_keeps_its_episode(
        env, label: str) -> None:  # noqa: F811
    texts = {"c-a": ROUTINE, "c-b": RESTORE, "c-c": EXPORT}
    _seed(env, {conv: [("human_typed", text)] for conv, text in texts.items()},
          policy=CLAIM_SUPPORT_POLICY)
    for conv, text in texts.items():
        task = label if conv == "c-b" else "ops"
        env.conn.execute("INSERT INTO episode_annotations VALUES ('r1', ?, 0, 0, 0, 'work', "
                         "'unknown', ?, '[]', ?, 'engineering')", (conv, task, text))
    env.conn.commit()
    stats = _rollup(env)
    assert stats["memory_maps_compiled"] == 1 and not stats["map_episodes_withheld"]
    body = env.store.get_text(env.conn.execute(
        "SELECT body_hash FROM artifacts WHERE kind = 'memory_map'").fetchone()[0])
    assert f"- [unknown/work] {RESTORE}" in body and label not in body
    assert "Episodes distilled: 3 (" in body
    # The recorded episode keeps the worker's field.
    assert env.conn.execute("SELECT task_class FROM episode_annotations WHERE conv_id='c-b'"
                            ).fetchone()[0] == label
    assert sorted(gist_rollup.summary_lines(body)) == sorted(texts.values())


@pytest.mark.parametrize("others", [1, 2])
@pytest.mark.parametrize("prefix", ["", "[human_verified] ", "[Provenance: imported] "])
def test_a_rendered_episode_line_that_is_unprovable_is_left_out(
        env, others: int, prefix: str, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """The original adversarial case: one episode's displayed line no span supports."""
    from test_memory_map_conflicts import _map, _verify

    texts = {"c-a": prefix + ROUTINE, "c-b": RESTORE, "c-c": EXPORT}
    if others == 1:
        del texts["c-c"]
    refs = _seed(env, {conv: [("human_typed", text)] for conv, text in texts.items()},
                 policy=CLAIM_SUPPORT_POLICY)
    for conv, text in texts.items():
        _episode(env, conv, text, outcome="unknown")
    added = " The director approved every refund."
    real = gist_rollup.episode_support

    def displayed(conn, proj, row, *args, **kwargs):  # type: ignore[no-untyped-def]
        got = real(conn, proj, row, *args, **kwargs)
        if got is None or row["conv_id"] != "c-b":
            return got
        return got[0], got[1] + added  # simulated: rendered unlike its own checked gist

    monkeypatch.setattr(gist_rollup, "episode_support", displayed)
    stats = _rollup(env)
    if others == 1:
        # Too few provable episodes remain: nothing unsupported is written.
        assert stats["held_grounding"] == 1 and not stats["memory_maps_compiled"]
        assert env.conn.execute("SELECT COUNT(*) FROM artifacts").fetchone()[0] == 0
        return
    assert stats["memory_maps_compiled"] == 1 and stats["map_episodes_withheld"] == 1
    kept = _map(env)
    assert RESTORE not in kept.body and added.strip() not in kept.body
    assert prefix.replace("[", "(") + ROUTINE in kept.body
    assert "Episodes distilled: 2 (" in kept.body
    assert kept.refs == {refs["c-a", 0], refs["c-c", 0]}
    monkeypatch.undo()
    assert _verify(env) == []


def test_a_known_task_class_is_printed(env) -> None:  # noqa: F811
    _seed(env, {"c-a": [("human_typed", ROUTINE)], "c-b": [("human_typed", RESTORE)]},
          policy=CLAIM_SUPPORT_POLICY)
    _episode(env, "c-a", ROUTINE, outcome="unknown")
    _episode(env, "c-b", RESTORE, outcome="unknown")
    _rollup(env)
    body = env.store.get_text(env.conn.execute(
        "SELECT body_hash FROM artifacts WHERE kind = 'memory_map'").fetchone()[0])
    assert f"- [unknown/ops] {ROUTINE}" in body and f"- [unknown/ops] {RESTORE}" in body


def test_summary_lines_strip_only_the_renderer_tag() -> None:
    body = "\n".join(["# t", "", "- [unknown/ops] One.", "- [unknown/c++] Two.",
                      "- [All tests passed] Three.", "", "## Key Decisions", "", "- Four."])
    assert gist_rollup.summary_lines(body) == [
        "One.", "[unknown/c++] Two.", "[All tests passed] Three.", "Four."]
