"""Claim-versus-evidence support: supported paraphrases pass, invented technical facts fail.

Every case is synthetic. Positive cases are the paraphrases an honest worker writes
(including the golden-suite recipes); negative cases each change exactly one meaningful
detail and must be rejected with a stable reason code.
"""

from __future__ import annotations

import pytest

from aitopsy.policy.support import (
    REASONS,
    Evidence,
    check_support,
    fold_text_support,
    short_correction,
    statement_units,
    success_evidence,
    support_literals,
    verbatim_assertion,
)
from aitopsy.policy.support_lex import best_windows, hard_literals

TECH = "The cache layer in src/cache.py expires entries after 60 seconds."
DENIAL = "Do NOT set the timeout to 30s in src/cache.py."
QUESTION = "Should we set the timeout to 30s in src/cache.py?"
PAIR = "Set read timeout to 30s and connect timeout to 5s for the proxy."
PYTEST_OK = "collected 12 items, 12 passed in 0.4s for the loader tests"
PYTEST_MIXED = "collected 12 items, 11 passed, 1 failed in 0.4s after the loader fix"


def _cut(context: str, quote: str) -> Evidence:
    return Evidence(quote, context=context, offset=context.index(quote))


@pytest.mark.parametrize("turn", [
    "Keep three copies of the report in src/archive.py because the contract requires it.",
    "The contract requires it, so keep three copies of the report in src/archive.py.",
    "Keep three copies of the report in src/archive.py; the contract requires a signed receipt.",
])
def test_explanation_must_be_inside_the_cited_excerpt(turn: str) -> None:
    base = "keep three copies of the report in src/archive.py"
    quote = _cut(turn, base if base in turn else base.capitalize())
    claim = base.capitalize() + " because the contract requires it."
    assert check_support(base.capitalize() + ".", [quote])
    assert not check_support(claim, [quote])
    assert not check_support(claim, [quote, Evidence(claim, paraphrase=True)])
    assert check_support(claim, [quote, "The contract requires it."])


SUPPORTED_CASES = [
    ("paraphrase", "Cache entries in src/cache.py expire after 60 seconds", [TECH]),
    ("attached unit", "src/cache.py expires cache entries after 60s", [TECH]),
    ("converted unit", "src/cache.py expires cache entries after 60000 ms", [TECH]),
    ("new label", "The cache TTL in src/cache.py is 60 seconds", [TECH]),
    ("kept denial", "Do not set the timeout to 30s in src/cache.py",
     [_cut(DENIAL, "set the timeout to 30s in src/cache.py")]),
    ("both values", "Set read timeout to 30s and connect timeout to 5s", [PAIR]),
    ("number word", "`retry_with_backoff` lives in src/net/fetch.py with three attempts",
     ["I added retry_with_backoff to src/net/fetch.py using three attempts."]),
    ("digit for word", "src/net/fetch.py retries 3 attempts with retry_with_backoff",
     ["I added retry_with_backoff to src/net/fetch.py using three attempts."]),
    ("observed pass", "The loader tests passed in 0.4s", [PYTEST_OK]),
    ("contrast kept", "Use Redis for the cache, not Memcached",
     ["We use Redis for caching, not Memcached."]),
    ("golden loader", "`load_config` moved out of demo.settings; fix imports in "
     "src/demo/config.py",
     ["The function load_config moved; I updated the import in src/demo/config.py "
      "accordingly."]),
    ("golden rule", "Always run `uv run pytest -q --maxfail=1` before saying the loader is "
     "fixed", ["Always run uv run pytest -q --maxfail=1 before saying the loader is fixed."]),
    ("golden deploy", "`make deploy` 401 errors trace back to the `GH_TOKEN` and "
     "`DATABASE_URL` settings",
     ["Deploy fails with 401; my GH_TOKEN is ${GITHUB_TOKEN} and DATABASE_URL is "
      "${DATABASE_URL}"]),
    ("golden build", "`fetch_builds` in src/ci/client.py must send "
     "`Authorization: Bearer ${BEARER_TOKEN}`",
     ["fetch_builds must send the header Authorization: Bearer ${BEARER_TOKEN} now; I "
      "updated src/ci/client.py accordingly."]),
    ("golden ledger", "`settlement_engine` shards accounts by region and replays the "
     "journal nightly",
     ["Design review for the internal ledger: settlement_engine shards accounts by region "
      "and replays the journal nightly before close"]),
    ("flag prefix", "Run pytest with --maxfail before merging",
     ["Always run pytest with --maxfail=1 before merging."]),
    ("comparator kept", "Keep at least 10 connections in the pool",
     ["Keep the pool at least 10 connections for staging."]),
    ("version", "Pin Python 3.11 in the CI matrix", ["Pin Python 3.11 in the CI matrix for now."]),
    ("bulleted spans", "- Read timeout is 30s\n- Connect timeout is 5s",
     ["The read timeout is 30s for the proxy.", "The connect timeout is 5s for the proxy."]),
    ("rationale label", "Use WAL mode for sqlite\n\nRationale: WAL keeps readers unblocked",
     ["Use WAL mode for sqlite because WAL keeps readers unblocked during writes."]),
    ("correction", "Use port 6432 for the replica, not 5432",
     ["No, the replica uses port 6432, not 5432."]),
]


@pytest.mark.parametrize(("name", "claim", "evidence"), SUPPORTED_CASES,
                         ids=[c[0] for c in SUPPORTED_CASES])
def test_supported_paraphrases_survive(name, claim, evidence):
    verdict = check_support(claim, evidence)
    assert verdict.supported, (name, verdict)


REJECTED_CASES = [
    ("changed number", "The cache layer in src/cache.py expires entries after 30 seconds",
     [TECH], "literal"),
    ("changed unit", "The cache layer in src/cache.py expires entries after 60 minutes",
     [TECH], "literal"),
    ("ms for s", "src/cache.py expires cache entries after 60 ms", [TECH], "literal"),
    ("invented unit", "Set the timeout to 30 seconds in settings.toml",
     ["Set timeout=30 in settings.toml for the API."], "literal"),
    ("sign", "Set the clock offset to -5 in ntp.conf",
     ["Set the clock offset to 5 in ntp.conf for the lab."], "literal"),
    ("version", "Pin Python 3.12 in the CI matrix",
     ["Pin Python 3.11 in the CI matrix for now."], "literal"),
    ("port", "The replica listens on port 6432", ["The replica listens on port 5432 by default."],
     "literal"),
    ("flag", "Run pytest with --maxfail=2 before merging",
     ["Always run pytest with --maxfail=1 before merging."], "literal"),
    ("operator", "Keep the pool at most 10 connections",
     ["Keep the pool at least 10 connections for staging."], "operator"),
    ("path", "The cache layer in src/store/cache.py expires entries after 60 seconds",
     [TECH], "literal"),
    ("host", "Fetch the inventory from inventory.example.net before deploys",
     ["Fetch the inventory from inventory.example.org before deploys."], "literal"),
    ("partial quote inverts a denial", "Set the timeout to 30s in src/cache.py",
     [_cut(DENIAL, "set the timeout to 30s in src/cache.py")], "polarity"),
    ("question as fact", "Set the timeout to 30s in src/cache.py",
     [_cut(QUESTION, "set the timeout to 30s in src/cache.py")], "question"),
    ("hedge as fact", "The leak comes from the cache layer",
     ["Maybe the leak comes from the cache layer, not sure."], "hedged"),
    ("always to never", "Never enable compression for the upload API",
     ["Always enable compression for the upload API responses."], "polarity"),
    ("dropped negation", "Use Memcached for caching", ["We use Redis for caching, not Memcached."],
     "polarity"),
    ("swapped values", "Set read timeout to 5s and connect timeout to 30s", [PAIR],
     "value_binding"),
    ("swap across spans", "- Read timeout is 5s\n- Connect timeout is 30s",
     ["The read timeout is 30s for the proxy.", "The connect timeout is 5s for the proxy."],
     "value_binding"),
    ("changed subject on one path", "The write timeout in src/cache.py is 30 seconds",
     ["The read timeout in src/cache.py is 30 seconds."], "subject"),
    ("unrelated conclusion sharing a filename", "src/cache.py leaks memory under heavy load",
     [TECH], "unrelated"),
    ("unrelated outcome", "All 28 packaging tests passed on Windows.",
     ["Keep database migrations idempotent across every deployment."], "literal"),
    ("unsupported pass", "The loader tests passed on the CI runner",
     ["The loader tests run on the CI runner every night."], "outcome"),
    ("request as result", "Added retry_with_backoff to src/net/fetch.py",
     ["Add a retry decorator to src/net/fetch.py with exponential backoff please"], "outcome"),
    ("plan as result", "Ran uv run pytest -q to reproduce the import failure",
     ["I will run uv run pytest -q to reproduce the import failure first."], "outcome"),
    ("pass against a failure", "All loader tests passed after the loader fix",
     [PYTEST_MIXED], "outcome_conflict"),
    ("success word in a rule", "The loader is fixed",
     ["Always run uv run pytest -q --maxfail=1 before saying the loader is fixed."], "outcome"),
    ("invented kafka", "Migrated Kubernetes Kafka cluster to port 9099 with zero downtime",
     [TECH], "literal"),
]


@pytest.mark.parametrize(("name", "claim", "evidence", "reason"), REJECTED_CASES,
                         ids=[c[0] for c in REJECTED_CASES])
def test_invented_or_inverted_details_are_rejected_with_a_reason(name, claim, evidence, reason):
    verdict = check_support(claim, evidence)
    assert not verdict.supported, name
    assert verdict.reason == reason, (name, verdict)
    assert verdict.reason in REASONS and verdict.unit


def test_no_evidence_and_paraphrase_only_evidence_are_never_support():
    assert check_support(TECH, []).reason == "empty_evidence"
    assert check_support(TECH, ["   "]).reason == "empty_evidence"
    # A validated claim may confirm wording but never a value on its own.
    assert check_support(TECH, [Evidence(TECH, paraphrase=True)]).reason == "empty_evidence"


def test_values_must_come_from_the_cited_excerpt_not_the_surrounding_turn():
    turn = "The proxy keeps a 5s connect timeout. The read timeout is 30s for the proxy."
    cited = _cut(turn, "The read timeout is 30s for the proxy.")
    assert check_support("The proxy read timeout is 30s", [cited])
    assert check_support("The proxy connect timeout is 5s", [cited]).reason == "literal"


def test_fold_text_is_bound_to_its_own_candidates():
    rows = [{"claim": "Do not set the timeout to 30s",
             "quote": "set the timeout to 30s in src/cache.py"}]
    assert fold_text_support("ADD_DECISION", "Do not set the timeout to 30s", rows)
    assert fold_text_support("ADD_DECISION", "Set the timeout to 30s", rows).reason == "polarity"
    assert fold_text_support("SUPERSEDE", "Do not set the timeout to 60s", rows
                             ).reason == "literal"
    assert fold_text_support("NOOP", None, rows)
    question = [{"claim": "Why does src/cache.py expire entries after 60 seconds?",
                 "quote": "why does src/cache.py expire entries after 60 seconds"}]
    assert fold_text_support("OPEN_MYSTERY", "Why does src/cache.py expire entries after 60s?",
                             question)
    assert not fold_text_support("ADD_DECISION", "src/cache.py expires entries after 60s",
                                 question)


def test_verbatim_assertion_is_reserved_for_complete_plain_sentences():
    rule = "Always run uv run pytest -q --maxfail=1 before saying the loader is fixed."
    assert verbatim_assertion("Always run `uv run pytest -q --maxfail=1` before saying the "
                              "loader is fixed", [Evidence(rule)])
    assert verbatim_assertion("No, use port 6432 not 5432.", [Evidence("No, use port 6432 "
                                                                       "not 5432.")])
    turn = "Keep the build green. Use port 6432 for the replica."
    assert verbatim_assertion("Use port 6432 for the replica.",
                              [_cut(turn, "Use port 6432 for the replica.")])
    ledger = ("settlement_engine shards accounts by region and replays the journal nightly "
              "before close")
    assert not verbatim_assertion("settlement_engine shards accounts by region",
                                  [Evidence(ledger)])
    assert not verbatim_assertion("Set the timeout to 30s in src/cache.py",
                                  [_cut(DENIAL, "set the timeout to 30s in src/cache.py")])
    assert not verbatim_assertion("Should we set the timeout to 30s in src/cache.py",
                                  [Evidence(QUESTION)])
    assert not verbatim_assertion("Use port 6432\n\nRationale: the replica moved",
                                  [Evidence("Use port 6432. Rationale: the replica moved.")])
    paraphrase = "The replica uses port 6432 instead of 5432"
    assert not verbatim_assertion(paraphrase, [Evidence("No, use port 6432 not 5432.")])
    assert check_support(paraphrase, [Evidence("No, use port 6432 not 5432.")])


@pytest.mark.parametrize(("text", "expected"), [
    ("No, use port 6432 not 5432.", True),
    ("Actually it's 30s, not 60s.", True),
    ("Use --maxfail=1 instead of --maxfail=3.", True),
    ("use the cache", False),
    ("No, use port 6432?", False),
    ("Maybe use port 6432, not 5432.", False),
    ("ok thanks", False),
    ("No " + "really " * 30 + "use port 6432.", False),
])
def test_short_explicit_correction_needs_form_value_and_plain_mood(text, expected):
    assert short_correction(text) is expected


def test_units_split_bullets_tags_and_labels():
    units = statement_units("- [resolved/bugfix] Fixed the loader. Tests pass.\n\n"
                            "Rationale: imports moved")
    assert units == ["Fixed the loader.", "Tests pass.", "imports moved"]


def test_literal_extraction_covers_meaningful_values_only():
    keys = [lit.key for lit in hard_literals(
        "Pin v4.1.0, use port 5432 and --maxfail=1 in src/app/main.py; utf-8 and sha256 "
        "stay identifiers; debug = false; https://docs.example.com/x; 2024-05-12; RFC 9110")]
    assert "ver:4.1.0" in keys and "num:5432" in keys and "flag:--maxfail=1" in keys
    assert "path:src/app/main.py" in keys and "bool:false" in keys and "date:2024-05-12" in keys
    assert "doc:RFC9110" in keys and "host:docs.example.com" in keys
    assert not any(k in keys for k in ("num:8", "num:256", "num:-8"))


def test_support_literals_feed_specificity_anchors():
    assert support_literals("Use port 6432 for the replica", "No, use port 6432 not 5432.") == [
        "6432"]
    assert support_literals("Use port 7000", "No, use port 6432 not 5432.") == []


def test_success_evidence_ignores_plans_requests_and_failures():
    assert success_evidence(PYTEST_OK)
    assert success_evidence("I updated the import in src/demo/config.py.")
    assert not success_evidence("Please fix the loader in src/demo/config.py")
    assert not success_evidence("I will run the tests next.")
    assert not success_evidence(PYTEST_MIXED)


@pytest.mark.parametrize("line", [
    "Make the tests pass.", "Get the tests passing.", "Run the suite and confirm it is fixed.",
    "Run the tests and make sure they pass.", "I expect the tests passed.",
    "The maintainers said the tests passed.", "The staging tests passed. My mistake.",
    "The staging tests passed. Then the staging tests failed.", "Some tests passed.",
])
def test_no_success_label_for_instructions_unconfirmed_or_mixed_results(line):
    assert not success_evidence(line)


@pytest.mark.parametrize("line", [
    "The migration is complete.", "I updated the import in src/demo/config.py.",
    "Test passed on Linux.", "Make succeeded.", "The staging tests failed. All passed on retry.",
])
def test_keep_plainly_reported_outcomes(line):
    assert success_evidence(line)


def test_best_windows_pick_the_relevant_sentence_with_exact_offsets():
    text = ("Hi there, thanks for the help today. " * 3
            + "The WAL backup stage in sqlite sync now copies the -wal file first. Bye.")
    (start, end), *_ = best_windows("Added WAL backup stage in sqlite sync", text)
    assert text[start:end].startswith("The WAL backup stage")
    assert end - start <= 400


def test_pathological_inputs_stay_bounded_and_deterministic():
    huge = "word " * 20000 + "src/cache.py expires entries after 60 seconds"
    verdict = check_support("src/cache.py expires entries after 60 seconds",
                            [Evidence("src/cache.py expires entries after 60 seconds",
                                      context=huge)])
    assert verdict.supported
    assert check_support("", [TECH]).supported
    assert check_support("```\n```", [TECH]).supported
    first = check_support("Set read timeout to 5s and connect timeout to 30s", [PAIR])
    assert first == check_support("Set read timeout to 5s and connect timeout to 30s", [PAIR])
