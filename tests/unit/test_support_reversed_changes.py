"""A replacement holds only while nothing later undoes it (plan item 167).

"We replaced Redis with RabbitMQ, but RabbitMQ was rolled back" no longer supports "Use
RabbitMQ": a later undo ("reverted the change", "it was undone", "Tom reverted it"), an
order to undo it ("it must be reverted"), an explicit return ("went back to Redis",
"then back to YAML", "restored Copper") or a later settled change of the same option
("then from JSON to TOML") supersedes it, in the same sentence or a later one of the
quote. Only an explicit return authorizes the earlier option again: a bare undo names no
restored option. Unrelated undos ("reverted the font change"), negated, hedged or
rejected ones keep the change. Simultaneous changes of different items stay apart, also
when one item adopts the option the other dropped. Every session, state directory,
config and sink is synthetic and under ``tmp_path``.
"""

from __future__ import annotations

import pytest
from test_support_replacements import _deliver

from aitopsy.policy import support_assignments as assignments
from aitopsy.policy import support_lex as lex
from aitopsy.policy.support import check_support

Q = "src/queue.py"
ROLLBACK = f"We replaced Redis with RabbitMQ in {Q}, but RabbitMQ was rolled back a week later."
RETURNED = f"We replaced Redis with RabbitMQ in {Q}, but later went back to Redis."
UNDO = f"We replaced Redis with RabbitMQ in {Q} and then reverted the change."
PEER = f"Ada replaced Redis with RabbitMQ in {Q}; Tom reverted it the next day."
REMOVED = (f"We replaced Redis with RabbitMQ in {Q}, but RabbitMQ was removed again after "
           "the outage.")
CONSEQUENCE = f"We replaced Redis with RabbitMQ in {Q}, which broke the workers, so it was undone."
MUST = f"Ravi replaced Redis with RabbitMQ in {Q} without approval and it must be reverted."
BACK = "We switched src/log.py from JSON to plain text, then switched back to JSON."
YAML = "We switched src/log.py from YAML to TOML, then back to YAML."
PRIOR = "We switched from Polar to Vega in src/plot.py but later returned to Polar."
RESET = "We replaced Copper with Silver in src/colors.py, then restored Copper."
LATER = "We went from CSV to JSON in src/wire.py but switched back to CSV."
REVERTED = "The survey in src/ui.py switched from blue to gold, then the team reverted it."
REVERSED = ("We switched the report from paper to email in src/report.py but that decision "
            "was reversed.")
NEWEST = "We switched from YAML to JSON in src/queue.py, then from JSON to TOML."
SEPARATE = "We replaced Oak with Elm in src/names.py. We reverted that change."
SWITCH = "We replaced Oak with Elm in src/names.py. We switched back to Oak."
IMPLICIT = "We switched src/db.py to DuckDB, then reverted it back to SQLite."
DISCARDED = "We adopted pnpm for src/web.ts, and later dropped it in favour of npm."
ADOPTION = "We adopted Cedar for src/index.py, then rolled it back."
WITHOUT = "I replaced tea with coffee in src/menu.py. The change was undone before launch."
CACHE = ("We switched the queue from Redis to RabbitMQ and the cache from Memcached to Redis "
         "in src/config.py.")
LOGS = "We switched the logs from S3 to GCS and the backups from GCS to Azure in src/storage.py."

REFUSED = [
    (ADOPTION, "Use Cedar in src/index.py."),
    (IMPLICIT, "Use DuckDB in src/db.py."),
    (DISCARDED, "Use pnpm for src/web.ts."),
    ("We switched src/view.py to Slate and then reverted it.", "Use Slate in src/view.py."),
    # undone, by the speaker or another person, in the same sentence or a later one
    (ROLLBACK, "Use RabbitMQ in src/queue.py."),
    (RETURNED, "Use RabbitMQ in src/queue.py."),
    (UNDO, "Use RabbitMQ in src/queue.py."),
    (PEER, "Use RabbitMQ in src/queue.py."),
    (REMOVED, "Use RabbitMQ in src/queue.py."),
    (CONSEQUENCE, "Use RabbitMQ in src/queue.py."),
    (MUST, "Use RabbitMQ in src/queue.py."),
    (REVERTED, "Use gold in src/ui.py."),
    (REVERSED, "Use email in src/report.py."),
    (SEPARATE, "Use Elm in src/names.py."),
    (WITHOUT, "Use coffee in src/menu.py."),
    # an explicit return or a later change of the same option
    (BACK, "Use plain text in src/log.py."),
    (YAML, "Use TOML in src/log.py."),
    (PRIOR, "Use Vega in src/plot.py."),
    (RESET, "Use Silver in src/colors.py."),
    (LATER, "Use JSON in src/wire.py."),
    (SWITCH, "Use Elm in src/names.py."),
    (NEWEST, "Use JSON in src/queue.py."),
    # a bare undo restores nothing: the earlier option stays superseded
    (ROLLBACK, "Use Redis in src/queue.py."),
    (UNDO, "Use Redis in src/queue.py."),
    # simultaneous changes of different items stay apart
    (CACHE, "Use RabbitMQ for the cache in src/config.py."),
    (LOGS, "Use GCS for the backups in src/storage.py."),
    # a hedged, planned or rejected return authorizes nothing
    ("We replaced Oak with Elm in src/x.py and may go back to Oak.", "Use Oak in src/x.py."),
    ("We replaced Oak with Elm in src/x.py but rejected going back to Oak.",
     "Use Oak in src/x.py."),
]

KEPT = [
    ("We adopted Cedar for src/index.py, then reverted the font change.",
     "Use Cedar in src/index.py."),
    ("We added Cedar to src/index.py but did not undo it.", "Use Cedar in src/index.py."),
    ("We moved src/index.py to Cedar but we may revert it.",
     "Use Cedar in src/index.py."),
    (IMPLICIT, "Use SQLite in src/db.py."),
    (DISCARDED, "Use npm for src/web.ts."),
    ("We switched src/view.py to Slate and did not undo it.", "Use Slate in src/view.py."),
    # an explicit, settled return or the newest change
    (BACK, "Use JSON in src/log.py."),
    (YAML, "Use YAML in src/log.py."),
    (PRIOR, "Use Polar in src/plot.py."),
    (RESET, "Use Copper in src/colors.py."),
    (LATER, "Use CSV in src/wire.py."),
    (RETURNED, "Use Redis in src/queue.py."),
    (NEWEST, "Use TOML in src/queue.py."),
    # each item keeps its own successor
    (CACHE, "Use Redis for the cache in src/config.py."),
    (CACHE, "Use RabbitMQ for the queue in src/config.py."),
    (LOGS, "Use Azure for the backups in src/storage.py."),
    (LOGS, "Use GCS for the logs in src/storage.py."),
    # unrelated, negated, rejected and kept undos leave the change in force
    ("We replaced Elm with Oak in src/site.py and kept Oak after the trial.",
     "Use Oak in src/site.py."),
    ("We replaced Elm with Oak in src/site.py and reverted the font change.",
     "Use Oak in src/site.py."),
    ("We replaced Elm with Oak in src/site.py and did not roll it back.",
     "Use Oak in src/site.py."),
    ("We replaced Oak with Elm in src/site.py but rejected the idea of reverting it.",
     "Use Elm in src/site.py."),
    ("We replaced the footer with a menu in src/page.py. The font change was undone.",
     "Use the menu in src/page.py."),
    # a historical account of the change is no recommendation
    (ROLLBACK, "We replaced Redis with RabbitMQ in src/queue.py."),
]


@pytest.mark.parametrize("change", [
    "adopted Cedar for src/index.py",
    "chose Cedar for src/index.py",
    "added Cedar to src/index.py",
    "moved src/index.py to Cedar",
    "moved src/index.py onto Cedar",
])
@pytest.mark.parametrize("undo", [
    "then rolled it back", "but we reverted that", "it was rolled back", "then undid it",
    "then reverted to Linden", "then went back to Linden", "then rolled it back to Linden",
])
def test_undo_with_no_named_predecessor(change: str, undo: str) -> None:
    quote = f"We {change}, {undo}."
    assert check_support(quote, [quote]).supported
    assert not check_support("Use Cedar in src/index.py.", [quote]).supported


def test_a_report_of_a_reversed_move_can_be_quoted_without_reviving_the_move() -> None:
    quote = "We approved the move to Cedar in src/index.py but later reversed it."
    assert check_support(quote, [quote]).supported
    assert not check_support("Use Cedar in src/index.py.", [quote]).supported
    assert not check_support("Move to Cedar in src/index.py.", [quote]).supported


@pytest.mark.parametrize(("quote", "claim"), REFUSED)
def test_an_undone_or_superseded_option_is_not_the_one_to_use(quote: str, claim: str) -> None:
    assert not check_support(claim, [quote]), claim


@pytest.mark.parametrize(("quote", "claim"), KEPT)
def test_a_settled_return_and_unrelated_undos_are_kept(quote: str, claim: str) -> None:
    verdict = check_support(claim, [quote])
    assert verdict.supported, verdict.describe()


@pytest.mark.parametrize("quote", sorted({q for q, _ in REFUSED + KEPT}))
def test_the_exact_quote_is_kept(quote: str) -> None:
    assert check_support(quote, [quote]).supported, quote


def _sents(quote: str) -> tuple[lex.Sentence, ...]:
    return tuple(lex.analyse(s.strip() + ".", evidence=True) for s in quote.split(". ")
                 if s.strip(" ."))


def test_the_revision_is_read_in_order_across_sentences() -> None:
    # A later sentence of the quote returns to the earlier option.
    first, second = _sents(SWITCH)
    (now,) = [c for c in assignments._revised((first, second)) if not c.undone]
    assert now.chosen_text == "Oak" and now.rejected_text == "Elm"
    use_oak, use_elm = lex.analyse("Use Oak in src/names.py."), lex.analyse(
        "Use Elm in src/names.py.")
    assert assignments.moved(use_oak, [first, second]) is None
    assert assignments.moved(use_elm, [first, second]) is not None
    assert assignments.unsupported_choice(use_elm, [first, second]) is not None
    assert assignments.unsupported_choice(use_oak, [first, second]) is None
    # A bare undo drops the successor without restoring the earlier option.
    (undone,) = assignments._revised(_sents(SEPARATE))
    assert undone.undone and undone.chosen_text == "Elm"


def test_a_later_change_supersedes_only_the_same_item() -> None:
    logs, backups = assignments._revised((lex.analyse(LOGS, evidence=True),))
    assert (logs.rejected_text, logs.chosen_text, logs.undone) == ("S3", "GCS", "")
    assert (backups.rejected_text, backups.chosen_text) == ("GCS", "Azure")
    old, new = assignments._revised((lex.analyse(NEWEST, evidence=True),))
    assert old.undone and not new.undone and new.chosen_text == "TOML"


def test_replacement_use_sees_the_undo_and_the_item() -> None:
    sent = lex.analyse(ROLLBACK, evidence=True)
    assert assignments.replacement_use(lex.analyse("Use RabbitMQ in src/queue.py."), sent) is False
    sent = lex.analyse(CACHE, evidence=True)
    assert assignments.replacement_use(
        lex.analyse("Use RabbitMQ for the cache in src/config.py."), sent) is False
    sent = lex.analyse(BACK, evidence=True)
    assert assignments.replacement_use(lex.analyse("Use JSON in src/log.py."), sent) is True


@pytest.mark.parametrize(("quote", "old", "new"), [
    ("We used Redis in src/queue.py until we replaced it with RabbitMQ.", "Redis", "RabbitMQ"),
    ("Redis was used in src/queue.py until it was replaced by RabbitMQ.", "Redis", "RabbitMQ"),
    ("Redis was used in src/queue.py until RabbitMQ replaced it.", "Redis", "RabbitMQ"),
    ("We used Silk in src/format.py until we replaced it with Linen.", "Silk", "Linen"),
])
def test_it_names_the_option_used_before_the_change(quote: str, old: str, new: str) -> None:
    sent = lex.analyse(quote, evidence=True)
    (change,) = assignments._replacements(sent)
    assert (change.rejected_text, change.chosen_text) == (old, new)
    claim = lex.analyse(f"Use {new} in src/x.py.")
    assert assignments.replacement_use(claim, sent) is True
    assert assignments.moved(lex.analyse(f"Use {old} in src/x.py."), [sent]) is not None


def test_an_ambiguous_it_names_no_option() -> None:
    sent = lex.analyse("We used Redis and Kafka in src/queue.py until we replaced it with "
                       "RabbitMQ.", evidence=True)
    assert assignments._replacements(sent) == ()


def test_reading_is_bounded_on_hostile_text() -> None:
    text = ("We replaced c0 with d0 in src/ops.py" + ", then reverted it" * 400
            + ", then went back to c0" * 400 + ".")
    sent = lex.analyse(text, evidence=True)
    assert len(assignments._revised((sent,))) <= 24
    assert check_support("Use d0 in src/ops.py.", [text]) is not None


# -- the real CLI: worker pack -> map -> fold -> compile -> verify -> sync -> search --------
@pytest.mark.parametrize(("quote", "claim"), [
    (ADOPTION, "Use Cedar in src/index.py."),
    (IMPLICIT, "Use DuckDB in src/db.py."),
    (DISCARDED, "Use pnpm for src/web.ts."),
    (ROLLBACK, "Use RabbitMQ in src/queue.py."),
    (MUST, "Use RabbitMQ in src/queue.py."),
    (BACK, "Use plain text in src/log.py."),
    (SEPARATE, "Use Elm in src/names.py."),
    (LOGS, "Use GCS for the backups in src/storage.py."),
])
def test_cli_refuses_the_undone_option(tmp_path, quote: str, claim: str) -> None:
    assert _deliver(tmp_path, quote, claim) == {"rejected": True}


@pytest.mark.parametrize(("quote", "claim"), [
    (BACK, "Use JSON in src/log.py."),
    (CACHE, "Use Redis for the cache in src/config.py."),
    (ROLLBACK, ROLLBACK),
])
def test_cli_delivers_the_restored_option_and_the_history(tmp_path, quote: str,
                                                          claim: str) -> None:
    got = _deliver(tmp_path, quote, claim)
    assert got["checks"] == 18 and got["opened"] == [True]
    assert [claim in body for body in got["bodies"]] == [True]
