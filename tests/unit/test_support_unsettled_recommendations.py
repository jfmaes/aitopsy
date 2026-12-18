"""An earlier practice or an open question is no current instruction (synthetic, item 173).

"We used to keep the invoices in Airtable but now use Notion" reports a former practice
and its successor; "Maple was our former scheduler" and "Old host: Linode" name an
earlier option; "The team is still deciding whether to pin the compiler" leaves the
action open. None of them tells the reader to use Airtable, Maple or Linode or to pin the
compiler, so a restatement as a bare command is refused. The successor, a later firm
decision, the current side of a former choice, an explanation of what a tool is used to
do, history stated as history and a firm instruction beside an open question keep their
support. Verbs and objects differ from the qualification probes on purpose; nothing here
is special-cased.
"""

from __future__ import annotations

import pytest
from test_support_verb_forms import _anchor, _deliver, _map, _proposed

from aitopsy.policy.support import check_support, fold_text_support
from aitopsy.policy.support_force import shifts
from aitopsy.policy.support_lex import analyse

# (name, evidence, wrong restatement as a command)
WRONG = [
    ("former store with a successor", "We used to keep the invoices in Airtable but now use "
     "Notion in src/books.py.", "Use Airtable in src/books.py."),
    ("former action with a successor", "Our team used to compress the logs in src/logs.py "
     "but now deletes them.", "Compress the logs in src/logs.py."),
    ("former tool, no successor", "We used to deploy the site with Netlify in src/site.py.",
     "Use Netlify in src/site.py."),
    ("former by copula", "Maple was our former scheduler and Birch is our current one in "
     "src/jobs.py.", "Use Maple in src/jobs.py."),
    ("former by label", "Old host: Linode. New host: Hetzner in src/infra.py.",
     "Use Linode in src/infra.py."),
    ("former choice, earlier side", "We used to prefer Vim over Emacs in src/editor.py but "
     "now use Emacs.", "Use Vim in src/editor.py."),
    ("still deciding whether", "The team is still deciding whether to pin the compiler in "
     "src/build.py.", "Pin the compiler in src/build.py."),
    ("weighing whether", "Our leads are weighing whether to rotate the keys in src/auth.py.",
     "Rotate the keys in src/auth.py."),
    ("deciding if we should", "We are deciding if we should rename the bucket in src/s3.py.",
     "Rename the bucket in src/s3.py."),
    ("asked to decide whether", "Please decide whether to delete the drafts in "
     "src/notes.py.", "Delete the drafts in src/notes.py."),
    ("yet to decide whether", "Ana has yet to decide whether to merge the branches in "
     "src/repo.py.", "Merge the branches in src/repo.py."),
]

# (name, evidence, faithful restatement or valid instruction)
KEPT = [
    ("current side of a former choice", "We used to prefer Vim over Emacs in src/editor.py "
     "but now use Emacs.", "Use Emacs in src/editor.py."),
    ("successor", "We used to keep the invoices in Airtable but now use Notion in "
     "src/books.py.", "Use Notion in src/books.py."),
    ("current by copula", "Maple was our former scheduler and Birch is our current one in "
     "src/jobs.py.", "Use Birch in src/jobs.py."),
    ("current by label", "Old host: Linode. New host: Hetzner in src/infra.py.",
     "New host: Hetzner in src/infra.py."),
    ("what a tool is used to do", "Gzip is used to compress the logs in src/logs.py.",
     "Use Gzip in src/logs.py."),
    ("affirmative instruction", "Use Redis to cache the sessions in src/cache.py.",
     "Use Redis in src/cache.py."),
    ("history as history", "We used to deploy the site with Netlify in src/site.py.",
     "We used to deploy the site with Netlify in src/site.py."),
    ("later firm decision", "We debated whether to rotate the keys in src/auth.py and then "
     "decided to rotate the keys.", "Rotate the keys in src/auth.py."),
    ("firm decision", "We decided to archive the tickets in src/desk.py.",
     "Archive the tickets in src/desk.py."),
    ("former practice kept by a later decision", "We used to deploy with Netlify, and we "
     "decided to keep Netlify in src/site.py.", "Keep Netlify in src/site.py."),
    ("other subject beside an open question", "We are still deciding whether to pin the "
     "compiler in src/build.py; pin the linter in src/build.py.",
     "Pin the linter in src/build.py."),
    ("faithful open question", "Our leads are weighing whether to rotate the keys in "
     "src/auth.py.", "Our leads are weighing whether to rotate the keys in src/auth.py."),
]


def _ids(rows: list[tuple]) -> list[str]:
    return [row[0] for row in rows]


@pytest.mark.parametrize(("name", "evidence", "wrong"), WRONG, ids=_ids(WRONG))
def test_a_former_practice_or_open_question_is_no_command(name, evidence, wrong):
    assert check_support(evidence, [evidence]), name
    assert not check_support(wrong, [evidence]), name
    anchor = _anchor(evidence)
    assert _map(evidence, wrong, anchor)[0] is None, name
    assert not fold_text_support("ADD_DECISION", wrong, [{"claim": evidence, "quote": evidence}])
    assert not _proposed(wrong, evidence, anchor), name


@pytest.mark.parametrize(("name", "evidence", "claim"), KEPT, ids=_ids(KEPT))
def test_successors_decisions_and_history_keep_their_support(name, evidence, claim):
    verdict = check_support(claim, [evidence])
    assert verdict, (name, verdict)
    anchor = _anchor(evidence)
    kept, reasons = _map(evidence, claim, anchor)
    assert kept is not None and kept.claim == claim, (name, reasons)
    assert fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])


def test_an_open_question_is_a_modal_shift_not_a_decision():
    held = analyse("We are deciding if we should rename the bucket in src/s3.py.")
    found = [(s.kind, s.words) for s in shifts(analyse("Rename the bucket in src/s3.py."),
                                               held) if s.family == "modal"]
    assert ("dropped", ("if", "Rename")) in found, found
    # A decision made is no open question.
    held = analyse("We decided to rename the bucket in src/s3.py.")
    assert not [s for s in shifts(analyse("Rename the bucket in src/s3.py."), held)
                if s.family == "modal"]


# -- the real CLI: plan-run, a pull worker's Map answer, run, verify, sync ------------------
def test_the_cli_refuses_a_former_option_and_keeps_its_successor(tmp_path):
    typed = "We used to keep the invoices in Airtable but now use Notion in src/books.py."
    wrong, good = "Use Airtable in src/books.py.", "Use Notion in src/books.py."
    _accepted, bodies = _deliver(tmp_path / "wrong", typed, wrong)
    assert not any(wrong in body for body in bodies), bodies
    accepted, bodies = _deliver(tmp_path / "good", typed, good)
    assert accepted and any(good in body for body in bodies), bodies


def test_the_cli_refuses_an_open_question_as_a_command(tmp_path):
    typed = "The team is still deciding whether to pin the compiler in src/build.py."
    wrong = "Pin the compiler in src/build.py."
    accepted, bodies = _deliver(tmp_path / "exact", typed, typed)
    assert accepted and any(typed in body for body in bodies), bodies
    _accepted, bodies = _deliver(tmp_path / "command", typed, wrong)
    assert not any(wrong in body for body in bodies), bodies


def test_the_cli_keeps_the_current_side_of_a_former_choice(tmp_path):
    typed = "We used to prefer Vim over Emacs in src/editor.py but now use Emacs."
    good = "Use Emacs in src/editor.py."
    accepted, bodies = _deliver(tmp_path / "good", typed, good)
    assert accepted and any(good in body for body in bodies), bodies
