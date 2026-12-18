"""Pure rules of ``aitopsy review-signals``: exact units, honest categories, safe refusals.

Every unit is an exact substring of the turn (its offsets reopen exactly these characters);
a negation or condition of the same sentence is never cut off; layout, markup, commands,
fillers and claims about the user are skipped; personal, secret, unsafe and restricted text
is withheld; categories come from visible wording in several languages; and coverage needs
a citation of every word of the excerpt.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from aitopsy import cli
from aitopsy.policy.restricted import RestrictedMatcher
from aitopsy.utilization import signal_text as st
from aitopsy.utilization.signals import coverage, open_command

ROOT = Path(__file__).resolve().parents[2]


def _units(text: str) -> list[str]:
    found, _skipped = st.units(text)
    for unit in found:
        assert 0 <= unit.start < unit.end <= len(text)
    return [text[u.start:u.end] for u in found]


def _category(text: str, author: str = "human_typed") -> str | None:
    return st.judge(text, author=author).category


def test_units_are_exact_sentences_and_lines() -> None:
    text = ("We decided to keep the parser in src/parse.py, e.g. for the nightly export. "
            "Never retry more than twice!\n"
            "- First run the migration, then restart the API.\n"
            "1. Pin uv to 0.9 in the lockfile.\n"
            "\n"
            "Is the cache warm? It is not.")
    assert _units(text) == [
        "We decided to keep the parser in src/parse.py, e.g. for the nightly export.",
        "Never retry more than twice!",
        "First run the migration, then restart the API.",
        "Pin uv to 0.9 in the lockfile.",
        "Is the cache warm?",
        "It is not.",
    ]
    assert _units("我们决定使用PostgreSQL作为主数据库。之后再讨论缓存。") == [
        "我们决定使用PostgreSQL作为主数据库。", "之后再讨论缓存。"]


def test_a_late_sentence_in_a_long_message_is_its_own_unit() -> None:
    sentence = "We decided to use one invoice export per day in src/ledger.py."
    text = "ordinary cache maintenance. " * 400 + sentence + " preparing test output." * 514
    found = _units(text)
    assert sentence in found and found.count(sentence) == 1
    unit = next(u for u in st.units(text)[0] if text[u.start:u.end] == sentence)
    assert text.index(sentence) == unit.start  # the exact offsets of the late sentence


def test_code_markup_quotes_and_headings_are_never_units() -> None:
    text = ("# Decision log\n"
            "> We decided to drop the cache (quoted from another thread).\n"
            "```\nWe decided to delete the archive bucket.\n```\n"
            "<system-reminder>Always use the cache.</system-reminder> "
            "The parser must accept empty rows in src/csv.py.\n"
            "<!-- We decided nothing here -->\n"
            "| a | b |\n"
            "Use List<String> for the ids in the parser module.\n"
            "<thinking>We decided to hide this reasoning forever")
    assert _units(text) == ["The parser must accept empty rows in src/csv.py.",
                            "Use List<String> for the ids in the parser module."]
    _found, skipped = st.units(text)
    assert skipped["layout"] == 3 and skipped["markup"] >= 2


@pytest.mark.parametrize(("text", "author", "category"), [
    ("No, use 45 seconds for the invoice timeout in src/ledger.py instead of 20 seconds.",
     "human_typed", "correction"),
    ("Actually the export runs weekly, not daily, in src/ledger.py.", "human_typed",
     "correction"),
    ("We decided to use one invoice export per day in src/ledger.py.", "human_typed",
     "decision"),
    ("Never push --force to main, use a revert commit instead.", "human_typed", "constraint"),
    ("The nightly job must finish before 06:00 in src/cron.py.", "human_typed", "constraint"),
    ("Please always answer in French and keep replies short.", "human_typed", "preference"),
    ("I prefer small commits with one change each.", "human_pasted", "preference"),
    ("First run the migration script, then restart the API server.", "human_typed",
     "workflow"),
    ("If the upload fails, retry twice with a fresh token.", "human_typed", "workflow"),
    ("The import crashed because the header row was empty.", "assistant", "reported_failure"),
    ("The build failed because the lockfile was stale in uv.lock.", "assistant",
     "reported_failure"),
    ("This happens because the cache key ignores the locale.", "assistant", "explanation"),
    ("Set the pool timeout in src/cache.py to 30 seconds.", "assistant", "explanation"),
    ("All 42 tests pass now after pinning the parser.", "assistant", "reported_success"),
    ("How should an invoice be sorted in src/ledger.py?", "human_typed", "question"),
    ("The ledger module lives in src/ledger.py next to the exporter.", "human_typed",
     "technical_context"),
    ("Nous avons décidé d'utiliser PostgreSQL pour la base de données.", "human_typed",
     "decision"),
    ("Bitte verwende immer pnpm statt npm in diesem Projekt.", "human_typed", "preference"),
    ("Nunca hagas deploy los viernes por la tarde.", "human_typed", "constraint"),
    ("我们决定使用PostgreSQL作为主数据库。", "human_typed", "decision"),
    ("Сегодня мы обсуждали архитектуру сервиса и выбрали очередь сообщений.", "human_typed",
     "other"),
])
def test_categories_follow_visible_wording(text: str, author: str, category: str) -> None:
    verdict = st.judge(text, author=author)
    assert (verdict.category, verdict.skip, verdict.withhold) == (category, None, None)
    assert verdict.cue and verdict.cue != ""


def test_a_preference_is_only_ever_the_owner_s() -> None:
    assert _category("Please always answer in French and keep replies short.") == "preference"
    verdict = st.judge("Please let me know if the export in src/ledger.py needs more work.",
                       author="assistant")
    assert verdict.category != "preference"


@pytest.mark.parametrize(("text", "author", "skip"), [
    ("Ok thanks.", "human_typed", "short"),
    ("ordinary cache maintenance.", "human_typed", "filler"),
    ("Let me check src/ledger.py first.", "assistant", "filler"),
    ("Thanks, that looks good to me now.", "human_typed", "filler"),
    ("All tests pass.", "assistant", "status"),
    ("Done, it works now.", "assistant", "status"),
    ("Assistant: I fixed the bug in src/x.py and all tests pass.", "human_typed",
     "impersonation"),
    ("**ChatGPT said:** we decided to drop the cache in src/cache.py.", "human_pasted",
     "impersonation"),
    ("You prefer tabs over spaces, so I used tabs in src/fmt.py.", "assistant", "attribution"),
    ('Bash({"command": "pytest -q tests/test_ledger.py"})', "assistant", "tool_call"),
    ("git commit -am 'fix the invoice export'", "human_typed", "command"),
    ("Run the tests && deploy the invoice service tonight.", "human_typed", "command"),
    ("x" * 401, "human_typed", "oversized"),
])
def test_non_observations_are_skipped(text: str, author: str, skip: str) -> None:
    assert st.judge(text, author=author).skip == skip


def test_personal_secret_unsafe_and_restricted_text_is_withheld() -> None:
    def withhold(text: str, matcher: object = None) -> str | None:
        return st.judge(text, author="human_typed", matcher=matcher).withhold

    assert withhold("I worked at Brightquill on the invoice import for src/ledger.py.") \
        == "personal"
    assert withhold("Use ${API_KEY} for the staging deploy in src/deploy.py.") == "secret"
    token = "ghp_" + "Ab3dE6gH9jK2mN5pQ8sT1vW4yZ7bC0dF3hJ6"
    assert withhold(f"The deploy token for src/deploy.py is {token} for now.") == "secret"
    assert withhold("Run `git push --force` on main to fix the history quickly.") == "unsafe"
    assert withhold("Never push --force to main, use a revert commit instead.") is None
    matcher = RestrictedMatcher.with_terms(["quarkline"])
    assert withhold("We decided to ship the Quarkline adapter in src/adapter.py.",
                    matcher) == "restricted"
    assert withhold("We decided to ship the adapter in src/adapter.py.", matcher) is None


def test_a_rule_that_cannot_evaluate_withholds(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_a: object, **_k: object) -> bool:
        raise RuntimeError("unreadable")

    monkeypatch.setattr(st, "personal_text", broken)
    verdict = st.judge("We decided to use one invoice export per day in src/ledger.py.",
                       author="human_typed")
    assert verdict.category is None and verdict.withhold is not None


def test_coverage_needs_every_word_of_the_excerpt() -> None:
    text = "Intro. We decided to use one export per day. Outro."
    a = text.index("We")
    b = text.index("day.") + 4
    assert coverage(a, b, text, [(a, b)]) == ("cited", "full")
    assert coverage(a, b, text, [(a, b - 1)]) == ("cited", "full")  # only the period left
    assert coverage(a, b, text, [(0, len(text))]) == ("cited", "full")
    assert coverage(a, b, text, [(a, a + 10), (a + 10, b)]) == ("cited", "full")
    assert coverage(a, b, text, [(a, a + 10)]) == ("uncited", "partial")
    assert coverage(a, b, text, [(0, 6)]) == ("uncited", "none")  # another sentence
    assert coverage(a, b, text, []) == ("uncited", "none")


def test_queries_are_plain_case_insensitive_terms() -> None:
    assert st.query_terms("  Invoice  TIMEOUT x ") == ["invoice", "timeout"]
    assert st.query_terms("缓存") == ["缓存"]
    assert st.matches("The Invoice Timeout is 45 seconds.", ["invoice", "timeout"])
    assert not st.matches("The invoice export.", ["invoice", "timeout"])
    assert len(st.query_terms(" ".join(f"w{i}" for i in range(20)))) == 8


def test_open_commands_quote_every_argument() -> None:
    ref = "claude_code-0123456789abcdef:3-3#10-42@0a1b2c3d"
    command = open_command(ref, "run_1", "__unknown__:chatgpt_export:0123456789ab", "private")
    assert command.startswith("aitopsy show '") and "'#" not in command
    import shlex

    assert shlex.split(command) == ["aitopsy", "show", ref, "--run", "run_1", "--project",
                                    "__unknown__:chatgpt_export:0123456789ab", "--lane",
                                    "private"]


def test_the_cli_mirrors_the_categories_and_documents_the_command() -> None:
    assert cli.SIGNAL_CATEGORIES == st.CATEGORIES
    schema = json.loads((ROOT / "schemas" / "v1" / "cli.json").read_text(encoding="utf-8"))
    assert "review-signals" in schema["$defs"]["command"]["enum"]
    usage = schema["$defs"]["arguments"]["properties"]["review-signals"]["const"]
    for flag in ("--store", "--unassigned", "--list-sources", "--coverage", "--category",
                 "--limit", "--offset", "--run", "--max-lane"):
        assert flag in usage
