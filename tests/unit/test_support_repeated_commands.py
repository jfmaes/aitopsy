"""An occurrence count stays with its command through modifiers and neighbouring counts."""

import pytest
from test_support_verb_forms import _anchor, _map

from aitopsy.policy.support import check_support, fold_text_support


@pytest.mark.parametrize(("evidence", "loss"), [
    ("Recheck the transfer for the client twice in src/fees.py before closing.",
     "Recheck the transfer for the client in src/fees.py before closing."),
    ("Retry the transfer for account 7 twice in src/transfer.py before aborting.",
     "Retry the transfer for account 7 in src/transfer.py before aborting."),
    ("When the test fails, run src/job.py no more than 3 times before stopping.",
     "When the test fails, run src/job.py before stopping."),
    ("Retry the upload twice and notify the owner once in src/queue.py after scheduling.",
     "Retry the upload and notify the owner once in src/queue.py after scheduling."),
    ("Retry uploads twice in src/time.py before giving up.",
     "Retry uploads in src/time.py before giving up."),
    ("Ping regional endpoints three times in src/net.py.",
     "Ping regional endpoints in src/net.py."),
    ("Ask the owner of region 2 twice before updating src/team.py.",
     "Ask the owner of region 2 before updating src/team.py."),
    ("Try src/job.py at most 5 times before reporting.",
     "Try src/job.py before reporting."),
    ("Run src/jobs.py twice before publishing.",
     "Run src/jobs.py before publishing."),
    ("Recheck account 2 twice in src/web.py.",
     "Recheck account 2 in src/web.py."),
    ("Repeat the test twice and notify the owner once in src/ci.py.",
     "Repeat the test twice and notify the owner in src/ci.py."),
    ("Review the draft twice and review the invoice once in src/lab.py.",
     "Review the draft and review the invoice once in src/lab.py."),
    ("Review the draft twice and review the invoice twice in src/lab.py.",
     "Review the draft and review the invoice twice in src/lab.py."),
    ("Print two labels twice in src/store.py before closing.",
     "Print two labels in src/store.py before closing."),
    ("Retry the request once the account clears in src/jobs.py.",
     "Retry the request twice once the account clears in src/jobs.py."),
    ("After the server starts, poll the connection to the cache twice in src/net.py.",
     "After the server starts, poll the connection to the cache in src/net.py."),
])
def test_command_keeps_its_own_occurrence_count(evidence, loss):
    assert check_support(evidence, [evidence])
    assert not check_support(loss, [evidence])
    assert not fold_text_support("ADD_DECISION", loss, [{"claim": evidence, "quote": evidence}])
    assert _map(evidence, loss, _anchor(evidence))[0] is None


@pytest.mark.parametrize(("source", "claim"), [
    ("We scanned the email for the client twice in src/post.py.",
     "We scanned the email for the client in src/post.py."),
    ("The clerk scanned the form twice and filed the invoice once in src/desk.py.",
     "The clerk scanned the form and filed the invoice once in src/desk.py."),
    ("Retry uploads twice in src/time.py before giving up.",
     "Retry uploads two times in src/time.py before giving up."),
    ("Print two labels twice in src/store.py before closing.",
     "Print two labels 2 times in src/store.py before closing."),
    ("Review the draft twice and review the invoice once in src/lab.py.",
     "Review the invoice once in src/lab.py."),
    ("Repeat the test twice and notify the owner once in src/ci.py.",
     "Notify the owner once in src/ci.py."),
    ("When the test fails, run src/job.py no more than 3 times before stopping.",
     "When the test fails, run src/job.py no more than three times before stopping."),
    ("Retry the transfer for account 7 twice in src/transfer.py before aborting.",
     "Retry the transfer for account 7 two times in src/transfer.py before aborting."),
])
def test_another_count_report_or_complete_instruction_survives(source, claim):
    assert check_support(claim, [source])
