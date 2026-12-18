"""Outcome binding, rule limitations, quoted values, mood and denial frames.

Every case is synthetic and written independently of the release challenge fixtures.
Each rejected statement keeps almost every word of its evidence but changes one thing a
reader relies on: which subject an outcome belongs to, a limitation on a rule ("only",
"until", "if", "sometimes", "temporarily"), an exact quoted or inline-code value, a
reported observation turned into a requirement, or a sentence its own turn frames as a
mistake.
Each one is paired with a faithful statement (a reordering, a partial summary, a
same-turn correction) that must keep its support.
"""

from __future__ import annotations

import time

import pytest
from test_support_pipeline import _artifact, _hold, _review, _seed, _spans, _sub_ref, env  # noqa: F401
from test_support_validation import _run

from aitopsy.evidence.grounding import statement_support
from aitopsy.policy.support import (
    REASONS,
    Evidence,
    check_support,
    fold_text_support,
    verbatim_assertion,
)
from aitopsy.policy.support_lex import analyse, hard_literals, retracts
from aitopsy.policy.support_scope import denied_regions, qualifiers


def _cut(context: str, quote: str, author: str | None = None) -> Evidence:
    return Evidence(quote, context=context, offset=context.index(quote), author=author)


def _reason(claim: str, evidence: str | Evidence) -> str | None:
    item = evidence if isinstance(evidence, Evidence) else Evidence(evidence)
    return check_support(claim, [item]).reason


# -- outcomes stay with their own subject ----------------------------------------------
MIXED = "In jobs/sync.py the parser checks passed, but the exporter checks failed."
THREE = ("On the build host lint passed, the schema suite failed and the smoke suite "
         "passed for web/app.py.")
EXPECT = ("I reran web/app.py: the login tests pass now, and I expect the billing tests "
          "to pass after the rebase.")
PLANNED = ("The ledger backfill in db/backfill.sql finished, and the audit backfill is "
           "planned for Monday.")
ELIDED = "The upload tests for web/app.py failed at first, then passed after the retry fix."
REPORTED = ("You said the cache tests in web/app.py passed, but the CI log shows they "
            "failed.")
SPLIT = "The importer suite for web/app.py passed. The exporter suite failed on Windows."

OUTCOME_KEPT = [
    (MIXED, "The parser checks in jobs/sync.py passed."),
    (MIXED, "In jobs/sync.py the exporter checks failed."),
    (MIXED, "The parser checks passed in jobs/sync.py, while the exporter checks failed."),
    (MIXED, MIXED),
    (THREE, "The smoke suite passed for web/app.py."),
    (THREE, "The schema suite failed for web/app.py."),
    (EXPECT, "The login tests for web/app.py pass now."),
    (PLANNED, "The ledger backfill in db/backfill.sql finished."),
    (ELIDED, "The upload tests for web/app.py passed after the retry fix."),
    (REPORTED, "The CI log shows the cache tests in web/app.py failed."),
    (SPLIT, "The importer suite for web/app.py passed."),
    ("Lint passed and 38 checks passed in ci/run.sh, but 2 checks failed.",
     "2 checks failed in ci/run.sh."),
]

OUTCOME_REJECTED = [
    ("borrowed", MIXED, "In jobs/sync.py the exporter checks passed.", "outcome_conflict"),
    ("swapped roles", MIXED,
     "In jobs/sync.py the parser checks failed, but the exporter checks passed.",
     "outcome_conflict"),
    ("overgeneralized", MIXED, "The checks in jobs/sync.py passed.", "outcome_conflict"),
    ("one of three", THREE, "The schema suite passed for web/app.py.", "outcome_conflict"),
    ("expected, not observed", EXPECT, "The billing tests for web/app.py passed.", "outcome"),
    ("planned, not done", PLANNED, "The audit backfill in db/backfill.sql finished.",
     "outcome"),
    ("planned, said done", PLANNED, "The audit backfill in db/backfill.sql is done.",
     "outcome"),
    ("later state", ELIDED, "The upload tests for web/app.py failed after the retry fix.",
     "outcome_conflict"),
    ("reported speech", REPORTED, "The cache tests in web/app.py passed.", "outcome_conflict"),
    ("other sentence", SPLIT, "The exporter suite for web/app.py passed.", "outcome_conflict"),
]


@pytest.mark.parametrize(("evidence", "claim"), OUTCOME_KEPT)
def test_an_outcome_stated_for_its_own_subject_keeps_support(evidence, claim):
    verdict = check_support(claim, [Evidence(evidence)])
    assert verdict.supported, verdict


@pytest.mark.parametrize(("case", "evidence", "claim", "reason"), OUTCOME_REJECTED,
                         ids=[c[0] for c in OUTCOME_REJECTED])
def test_an_outcome_moved_to_another_subject_is_rejected(case, evidence, claim, reason):
    assert reason in REASONS
    assert _reason(claim, evidence) == reason, case


def test_an_assistant_report_binds_outcomes_the_same_way():
    turn = ("I ran the suite for web/app.py: the parser tests passed and the exporter tests "
            "failed with a timeout.")
    quote = "the parser tests passed and the exporter tests failed with a timeout"
    item = _cut(turn, quote, author="assistant")
    assert check_support("The parser tests passed.", [item]).supported
    assert check_support("The exporter tests failed with a timeout.", [item]).supported
    assert check_support("The exporter tests passed.", [item]).reason == "outcome_conflict"
    # The same holds when the assistant only expects an outcome it never observed.
    hoped = _cut("The parser tests passed; the exporter tests should pass after my fix.",
                 "the exporter tests should pass after my fix", author="assistant")
    assert check_support("The exporter tests passed after the fix.",
                         [hoped]).reason == "outcome"


def test_a_summary_that_reports_the_mix_is_kept():
    claim = "In jobs/sync.py some checks passed and some failed."
    assert check_support(claim, [Evidence(MIXED)]).supported


# -- limitations on a rule -------------------------------------------------------------
ONLY = "Only purge the scratch tables in db/clean.sql after the nightly export."
TRAILING = "Pin the mirror in ops/mirror.sh for release candidates only."
UNTIL = "Suspend the mail relay in ops/relay.sh until the provider restores the quota."
FOR_NOW = "For now, send the backups from ops/backup.sh to the cold bucket."
OFTEN = "The cleanup task in jobs/gc.py occasionally leaves orphan rows."
PART = "The index rebuild in jobs/gc.py partially completed."
READONLY = "Mount the shared volume in ops/mount.sh read-only."

LIMIT_KEPT = [
    (ONLY, "Purge the scratch tables in db/clean.sql only after the nightly export."),
    (ONLY, "After the nightly export, only purge the scratch tables in db/clean.sql."),
    (TRAILING, "For release candidates only, pin the mirror in ops/mirror.sh."),
    (TRAILING, "Pin the mirror in ops/mirror.sh only for release candidates."),
    (UNTIL, "Until the provider restores the quota, suspend the mail relay in ops/relay.sh."),
    (UNTIL, "In ops/relay.sh temporarily suspend the mail relay until the provider restores "
            "the quota."),
    (FOR_NOW, "Send the backups from ops/backup.sh to the cold bucket for now."),
    (FOR_NOW, "Temporarily send the backups from ops/backup.sh to the cold bucket."),
    (OFTEN, "Occasionally the cleanup task in jobs/gc.py leaves orphan rows."),
    (OFTEN, "The cleanup task in jobs/gc.py sometimes leaves orphan rows."),
    (PART, "The index rebuild in jobs/gc.py completed partially."),
    (READONLY, "In ops/mount.sh mount the shared volume read-only."),
    ("Always lint web/app.py before pushing a branch.", "Lint web/app.py before pushing a branch."),
    ("Only 2 of the 40 checks in ci/run.sh failed.", "2 of the 40 checks in ci/run.sh failed."),
    ("Pin the mirror for release candidates only, and rebuild the index in ops/mirror.sh "
     "nightly.", "Rebuild the index in ops/mirror.sh nightly."),
    ("Disable retries in jobs/upload.py for 30 seconds after a 503.",
     "For 30 seconds after a 503, disable retries in jobs/upload.py."),
]

LIMIT_REJECTED = [
    ("only to always", ONLY,
     "Always purge the scratch tables in db/clean.sql after the nightly export."),
    ("only dropped", ONLY, "Purge the scratch tables in db/clean.sql after the nightly export."),
    ("trailing only dropped", TRAILING, "Pin the mirror in ops/mirror.sh."),
    ("trailing only to always", TRAILING,
     "Always pin the mirror in ops/mirror.sh for release candidates."),
    ("until to permanent", UNTIL, "Permanently suspend the mail relay in ops/relay.sh."),
    ("until dropped", UNTIL, "Suspend the mail relay in ops/relay.sh."),
    ("until to when", UNTIL,
     "Suspend the mail relay in ops/relay.sh when the provider restores the quota."),
    ("temporarily dropped", "Temporarily lower the batch size in jobs/import.py to 50 rows.",
     "Lower the batch size in jobs/import.py to 50 rows."),
    ("temporarily to permanently",
     "Temporarily lower the batch size in jobs/import.py to 50 rows.",
     "Permanently lower the batch size in jobs/import.py to 50 rows."),
    ("for now to from now on", FOR_NOW,
     "From now on, send the backups from ops/backup.sh to the cold bucket."),
    ("occasionally to always", OFTEN,
     "The cleanup task in jobs/gc.py always leaves orphan rows."),
    ("frequency dropped", OFTEN, "The cleanup task in jobs/gc.py leaves orphan rows."),
    ("partial to full", PART, "The index rebuild in jobs/gc.py fully completed."),
    ("partial dropped", PART, "The index rebuild in jobs/gc.py completed."),
    ("read-only dropped", READONLY, "Mount the shared volume in ops/mount.sh."),
    ("always to sometimes", "Always lint web/app.py before pushing a branch.",
     "Sometimes lint web/app.py before pushing a branch."),
    ("multi-clause restatement",
     "Pin the mirror for release candidates only, and rebuild the index in ops/mirror.sh "
     "nightly.", "Pin the mirror and rebuild the index in ops/mirror.sh nightly."),
]


@pytest.mark.parametrize(("evidence", "claim"), LIMIT_KEPT)
def test_a_statement_that_keeps_the_limitation_keeps_support(evidence, claim):
    verdict = check_support(claim, [Evidence(evidence)])
    assert verdict.supported, verdict


@pytest.mark.parametrize(("case", "evidence", "claim"), LIMIT_REJECTED,
                         ids=[c[0] for c in LIMIT_REJECTED])
def test_a_dropped_or_reversed_limitation_is_rejected(case, evidence, claim):
    assert _reason(claim, evidence) == "condition", case


@pytest.mark.parametrize(("context", "quote", "claim"), [
    ("Only rotate the signing keys in ops/keys.sh on the first Monday.",
     "rotate the signing keys in ops/keys.sh on the first Monday",
     "Rotate the signing keys in ops/keys.sh on the first Monday."),
    ("Serve the beta banner from web/app.py to internal testers only.",
     "Serve the beta banner from web/app.py",
     "Serve the beta banner from web/app.py."),
    ("Temporarily route uploads through ops/proxy.conf while the bucket is migrated.",
     "route uploads through ops/proxy.conf",
     "Route uploads through ops/proxy.conf."),
])
def test_a_quote_clipped_out_of_a_limited_rule_cannot_drop_the_limitation(context, quote,
                                                                         claim):
    assert check_support(claim, [_cut(context, quote)]).reason == "condition"
    assert check_support(context, [_cut(context, quote)]).supported


RESTORE = "Restore the snapshot in ops/restore.sh if the checksum differs."


@pytest.mark.parametrize(("evidence", "claim", "kept"), [
    (RESTORE, "If the checksum differs, restore the snapshot in ops/restore.sh.", True),
    (RESTORE, "Restore the snapshot in ops/restore.sh only if the checksum differs.", True),
    (RESTORE, "Restore the snapshot in ops/restore.sh after a checksum mismatch.", True),
    (RESTORE, "Restore the snapshot in ops/restore.sh.", False),
    ("Use the warm cache in web/c.py if possible.", "Use the warm cache in web/c.py.", True),
    ("Check if the lock file in ops/l.sh exists.",
     "Check whether the lock file in ops/l.sh exists.", True),
    ("When the import ran, the cache in web/c.py timed out.",
     "The cache in web/c.py timed out.", True),
])
def test_an_if_condition_is_kept_as_a_condition_or_by_its_content(evidence, claim, kept):
    verdict = check_support(claim, [Evidence(evidence)])
    assert verdict.supported is kept, verdict
    if not kept:
        assert verdict.reason == "condition"
        clipped = _cut(evidence, "Restore the snapshot in ops/restore.sh")
        assert check_support(claim, [clipped]).reason == "condition"


def test_qualifier_reader_ignores_minimizers_and_not_only():
    assert not qualifiers(analyse("Only 3 retries failed in jobs/upload.py."))
    assert not qualifiers(analyse("Not only the API but also the worker reads the token."))
    found = {cls for cls, *_ in qualifiers(analyse("Run it on Windows only until Friday."))}
    assert found == {"only", "temporary"}


# -- exact quoted and inline-code values -----------------------------------------------
SINGLE = "Choose the 'nightly' channel for builds in ops/ci.yml."
TICK = "Set the session store to `redis` in web/settings.py."
DOUBLE = 'Set the retention policy to "weekly" in ops/backup.sh.'

QUOTE_KEPT = [
    (SINGLE, "For builds in ops/ci.yml choose the 'nightly' channel."),
    (SINGLE, "Choose the nightly channel for builds in ops/ci.yml."),
    (SINGLE, 'Choose the "nightly" channel for builds in ops/ci.yml.'),
    (TICK, "In web/settings.py set the session store to redis."),
    (TICK, "Set the session store in web/settings.py to `redis`."),
    (DOUBLE, "In ops/backup.sh set the retention policy to weekly."),
    ("Don't cache the user's 'draft' notes in web/app.py.",
     "In web/app.py, don't cache the user's 'draft' notes."),
]

QUOTE_REJECTED = [
    ("single quote swap", SINGLE, "Choose the 'stable' channel for builds in ops/ci.yml."),
    ("single quote dropped and swapped", SINGLE,
     "Choose the stable channel for builds in ops/ci.yml."),
    ("backtick swap", TICK, "Set the session store to `memcached` in web/settings.py."),
    ("backtick dropped and swapped", TICK,
     "Set the session store to memcached in web/settings.py."),
    ("backtick case", "Set the log format to `JSON` in web/settings.py.",
     "Set the log format to `json` in web/settings.py."),
    ("double quote dropped and swapped", DOUBLE,
     "Set the retention policy to monthly in ops/backup.sh."),
    ("quoted value from the other clause",
     "Use 'archive' mode for reports and 'full' mode for exports in jobs/export.py.",
     "Use 'full' mode for reports in jobs/export.py."),
    ("contraction around a quote", "Don't cache the user's 'draft' notes in web/app.py.",
     "Don't cache the user's 'final' notes in web/app.py."),
]


@pytest.mark.parametrize(("evidence", "claim"), QUOTE_KEPT)
def test_a_kept_quoted_value_keeps_support(evidence, claim):
    verdict = check_support(claim, [Evidence(evidence)])
    assert verdict.supported, verdict


@pytest.mark.parametrize(("case", "evidence", "claim"), QUOTE_REJECTED,
                         ids=[c[0] for c in QUOTE_REJECTED])
def test_a_changed_quoted_value_is_rejected(case, evidence, claim):
    assert _reason(claim, evidence) in {"literal", "value_binding"}, case


def test_quoted_values_are_read_around_contractions_and_markdown():
    keys = [lit.key for lit in hard_literals(
        "It's the users' job to pick 'strict' mode, don't skip the admins' keys and use the "
        "`compact` layout, not the `only` flag, `--fast` or `30s`.") if lit.kind == "quoted"]
    assert keys == ["quote:strict", "quote:compact"]
    # Multi-word inline code (a command) stays soft; its flags and paths stay hard.
    kinds = {lit.kind for lit in hard_literals("Run `make deploy --env=stage` from ops/.")}
    assert "quoted" not in kinds and "flag" in kinds


@pytest.mark.parametrize(("evidence", "claim", "reason"), [
    ("Do _not_ purge the job queue in ops/q.sh during backups.",
     "Purge the job queue in ops/q.sh during backups.", "polarity"),
    ("**Only** expose the admin port in ops/net.sh on the VPN.",
     "Expose the admin port in ops/net.sh on the VPN.", "condition"),
    ("Dont restart the broker in ops/mq.sh during deploys.",
     "Restart the broker in ops/mq.sh during deploys.", "polarity"),
])
def test_markdown_and_apostrophe_free_contractions_keep_their_meaning(evidence, claim, reason):
    assert _reason(claim, evidence) == reason
    assert check_support(evidence.replace("_", "").replace("*", ""), [Evidence(evidence)])


# -- an observation is not a requirement -------------------------------------------------
OBSERVED = "We observed a 12 second pause in jobs/import.py during the last full import."
RULE = "Keep a 12 second pause in jobs/import.py before each batch."


@pytest.mark.parametrize(("evidence", "claim"), [
    (OBSERVED, "During the last full import we observed a 12 second pause in jobs/import.py."),
    (OBSERVED, "jobs/import.py had a 12 second pause during the last full import."),
    (RULE, "Before each batch keep a 12 second pause in jobs/import.py."),
    ("The cold start in ops/boot.sh took 12 seconds yesterday.",
     "We saw a 12 second cold start in ops/boot.sh yesterday."),
])
def test_the_mood_of_the_evidence_is_kept(evidence, claim):
    verdict = check_support(claim, [Evidence(evidence)])
    assert verdict.supported, verdict


@pytest.mark.parametrize(("evidence", "claim"), [
    (OBSERVED, "We require a 12 second pause in jobs/import.py during full imports."),
    (OBSERVED, "A 12 second pause in jobs/import.py must be kept during full imports."),
    (OBSERVED, "Add a 12 second pause in jobs/import.py during full imports."),
    (RULE, "We observed a 12 second pause in jobs/import.py before each batch."),
])
def test_an_observation_and_a_requirement_do_not_substantiate_each_other(evidence, claim):
    assert _reason(claim, evidence) == "modality"


# -- a statement framed as a mistake asserts nothing -------------------------------------
BAD_RULE = "Always compress the nightly dumps in ops/dump.sh with level 9."
BAD_CUT = BAD_RULE[:-1]
BAD_LOW = "always" + BAD_RULE[len("Always"):]
GOOD_RULE = "Compress the nightly dumps in ops/dump.sh with level 3."


@pytest.mark.parametrize(("turn", "quote"), [
    (f"It is a mistake to say: {BAD_RULE} That rule was wrong.", BAD_RULE),
    (f"It is a mistake to say: {BAD_RULE}", BAD_RULE),
    (f"{BAD_RULE} That rule was wrong.", BAD_RULE),
    (f"It is a mistake to write the following:\n{BAD_RULE}", BAD_RULE),
    (f"{BAD_CUT}, which is outdated.", BAD_CUT),
    (f"{BAD_CUT} - that was a mistake.", BAD_CUT),
    (f"~~{BAD_RULE}~~ {GOOD_RULE}", BAD_RULE),
    (f"The old runbook wrongly states: {BAD_RULE}", BAD_RULE),
    (f"A common misconception is that you should {BAD_LOW}", BAD_LOW),
])
def test_a_quote_framed_or_withdrawn_as_a_mistake_supports_nothing(turn, quote):
    verdict = check_support(BAD_RULE, [_cut(turn, quote)])
    assert verdict.reason == "retracted", (turn, verdict)
    assert not verbatim_assertion(BAD_RULE, [_cut(turn, quote)])


@pytest.mark.parametrize("intro", [
    "According to an obsolete policy, ",
    "An obsolete policy says that ",
    "The outdated memo advised that ",
    "As stated in the expired rules, ",
    "Under the superseded procedure, ",
    "Per the revoked authorization, ",
    "The withdrawn memo states that ",
    "The superseded handbook recommends: ",
])
def test_clipping_an_explicitly_retired_source_cannot_create_current_advice(intro):
    quote = "the courier may sign both forms"
    text = intro + quote + "."
    for source in (_cut(text, quote, "assistant"), Evidence(text)):
        assert _reason(quote, source) == "retracted"
        assert not verbatim_assertion(quote, [source])


@pytest.mark.parametrize("sentence", [
    "According to the current policy, the courier may sign both forms.",
    "Under the new rule, remove the obsolete device from the rack.",
    "An obsolete device requires the red adapter.",
    "The reviewer replaced the outdated instructions with the local procedure.",
    "The expired certificate must be removed before the next release.",
])
def test_descriptions_of_replacements_and_ordinary_legacy_equipment_remain_valid(sentence):
    assert not denied_regions(sentence)
    assert check_support(sentence, [Evidence(sentence)]).supported


def test_new_replacement_after_retired_guidance_stays_supported():
    text = "The withdrawn rule says to use level 9; use level 3 for nightly backups instead."
    current = "use level 3 for nightly backups instead"
    assert check_support(current, [_cut(text, current)]).supported


@pytest.mark.parametrize(("turn", "quote", "claim"), [
    ("No, that is wrong: compress the nightly dumps in ops/dump.sh with level 3.",
     "compress the nightly dumps in ops/dump.sh with level 3", GOOD_RULE),
    (f"It is a mistake to say: {BAD_RULE} {GOOD_RULE}", GOOD_RULE, GOOD_RULE),
    ("Earlier I said level 9; that was wrong, ops/dump.sh compresses with level 3.",
     "ops/dump.sh compresses with level 3", "ops/dump.sh compresses with level 3."),
    (f"{BAD_RULE} That was wrong. {GOOD_RULE}", GOOD_RULE, GOOD_RULE),
    (f"~~{BAD_RULE}~~ {GOOD_RULE}", GOOD_RULE, GOOD_RULE),
    (f"{BAD_RULE} That rule was wrong.", BAD_RULE,
     "Compressing the nightly dumps in ops/dump.sh with level 9 was wrong."),
])
def test_same_turn_corrections_and_final_statements_keep_support(turn, quote, claim):
    verdict = check_support(claim, [_cut(turn, quote)])
    assert verdict.supported, (turn, verdict)


@pytest.mark.parametrize("correction", [
    "Actually no, we changed our minds: use the smaller level.",
    "Wait, no: leave it at 3.",
    "On second thought, do not compress them.",
    "I changed my mind. Leave those alone.",
])
def test_same_turn_self_correction_blocks_a_current_instruction(correction):
    turn = f"{BAD_RULE} {correction}"
    for source in (Evidence(turn), _cut(turn, BAD_RULE)):
        assert check_support(BAD_RULE, [source]).reason == "retracted"
        assert not verbatim_assertion(BAD_RULE, [source])


def test_retraction_reader_accepts_any_short_noun_phrase_and_admissions():
    for text in ("That rule was wrong.", "This old guidance is incorrect.",
                 "The previous rule about imports was outdated.", "My mistake.",
                 "Sorry, that setting is not correct.", "I misspoke."):
        assert retracts(text), text
    for text in ("That rule keeps the build green.", "That is not wrong.",
                 "This makes the old value wrong.", "Actually no errors were reported.",
                 "Wait, no jobs are pending.", "The tests changed my mind about coverage."):
        assert not retracts(text), text


def test_denied_regions_cover_only_the_framed_content():
    text = "It is a mistake to say: use level 9; use level 3 instead."
    ((lo, hi),) = denied_regions(text)
    assert "level 9" in text[lo:hi] and "level 3" not in text[lo:hi]
    assert not denied_regions("No, that is wrong: use level 3.")


# -- every shared caller applies the same checks -------------------------------------------
@pytest.mark.parametrize(("text", "bad", "reason", "anchor"), [
    (MIXED, "In jobs/sync.py the exporter checks passed.", "outcome_conflict", "jobs/sync.py"),
    (ONLY, "Always purge the scratch tables in db/clean.sql after the nightly export.",
     "condition", "db/clean.sql"),
    (TICK, "Set the session store to `memcached` in web/settings.py.", "literal",
     "web/settings.py"),
    (OBSERVED, "We require a 12 second pause in jobs/import.py during full imports.",
     "modality", "jobs/import.py"),
])
def test_map_validation_and_fold_apply_the_same_checks(text, bad, reason, anchor):
    kept, reasons = _run([("human_typed", text)], text, text, anchors=(anchor,))
    assert kept is not None, reasons
    pruned, reasons = _run([("human_typed", text)], bad, text, anchors=(anchor,))
    assert pruned is None and f"support.{reason}" in reasons, reasons
    rows = [{"claim": text, "quote": text}]
    assert fold_text_support("ADD_DECISION", text, rows).supported
    assert fold_text_support("ADD_DECISION", bad, rows).reason == reason
    assert not verbatim_assertion(bad, [Evidence(text)])


def test_map_validation_rejects_a_quote_cut_from_a_mistake_frame():
    turn = f"It is a mistake to say: {BAD_RULE} That rule was wrong."
    kept, reasons = _run([("human_typed", turn)], BAD_RULE, BAD_RULE, anchors=("ops/dump.sh",))
    assert kept is None and "support.retracted" in reasons, reasons
    fixed = f"{BAD_RULE} That rule was wrong. {GOOD_RULE}"
    kept, reasons = _run([("human_typed", fixed)], GOOD_RULE, GOOD_RULE,
                         anchors=("ops/dump.sh",))
    assert kept is not None, reasons


def test_delivery_review_holds_a_clipped_quote_that_drops_a_limitation(env):  # noqa: F811
    text = "Only rotate the signing keys in ops/keys.sh on the first Monday."
    refs = _seed(env, {"c-keys": [("human_typed", text)]})
    part = "rotate the signing keys in ops/keys.sh on the first Monday"
    cut = _sub_ref(refs[("c-keys", 0)], text, part)
    (span,) = _spans(env, [cut])
    claim = "Rotate the signing keys in ops/keys.sh on the first Monday."
    assert statement_support(claim, [span]).reason == "condition"
    assert statement_support("Only rotate the signing keys in ops/keys.sh on the first Monday.",
                             [span]).supported
    doc = _artifact(env, "ar_keys", claim, [cut], tier="chat_extract")
    details = _hold(env, doc)
    assert details["rule"] == "grounding.unsupported" and details["support"] == "condition"
    honest = _artifact(env, "ar_keys_ok", text, [refs[("c-keys", 0)]], tier="human_verified")
    assert _review(env, honest)


def test_new_checks_stay_bounded_on_long_turns():
    filler = "The weather was calm and the build queue stayed short. " * 3000
    turn = filler + MIXED + " " + filler
    start = time.perf_counter()
    item = _cut(turn, MIXED)
    assert check_support("In jobs/sync.py the exporter checks failed.", [item]).supported
    assert check_support("In jobs/sync.py the exporter checks passed.",
                         [item]).reason == "outcome_conflict"
    bundle = [Evidence(f"Only rotate key {i} in ops/k{i}.sh on day {i}.") for i in range(200)]
    assert check_support("Always rotate key 7 in ops/k7.sh on day 7.",
                         bundle).reason == "condition"
    assert time.perf_counter() - start < 20
