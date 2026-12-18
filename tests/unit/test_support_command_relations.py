"""A new command on a cited object needs evidence for that action, not only the object.

A claim that opens with a command ("Use the new index", "Apply the migration") restates a
cited predicate only when that predicate names the same action, or when it is a positive
choice of the object and the command uses it ("We chose the local cache" -> "Use the local
cache"). Reversing a cited command ("Roll back" -> "Apply"), acting on an object the
evidence rejected ("We ruled out the new index" -> "Use the new index") or reading a
phrasal verb as its bare verb ("called off" -> "invoked") is another action.
"""

import pytest
from test_support_verb_forms import _anchor, _deliver, _map, _proposed

from aitopsy.policy.support import check_support, fold_text_support

# (evidence, altered claim, faithful claim)
ALTERED = [
    # a command reversed through a phrasal verb
    ("Roll back the data migration in src/tables.py immediately.",
     "Apply the data migration in src/tables.py immediately.",
     "Revert the data migration in src/tables.py immediately."),
    ("Shut down the local queue in src/service.py.",
     "Start the local queue in src/service.py.",
     "Stop the local queue in src/service.py."),
    ("Please shut down the printer in src/office.py today.",
     "Please start the printer in src/office.py today.",
     "Please stop the printer in src/office.py today."),
    # a rejection or refusal that names the object is no instruction to act on it
    ("We decided against a local cache for src/client.py.",
     "Use a local cache for src/client.py.",
     "We decided against a local cache for src/client.py."),
    ("The team decided against a local cache for src/client.py.",
     "Use a local cache for src/client.py.",
     "The team decided against a local cache for src/client.py."),
    ("The team voted against remote backups in src/jobs.py.",
     "Enable remote backups in src/jobs.py.",
     "The team voted against remote backups in src/jobs.py."),
    ("We ruled out the new index in src/db.py.",
     "Use the new index in src/db.py.",
     "We ruled out the new index in src/db.py."),
    ("We declined the invitation to the meeting in src/diary.py.",
     "Accept the invitation to the meeting in src/diary.py.",
     "We declined the invitation to the meeting in src/diary.py."),
    ("We turned down the offer from the landlord in src/home.py.",
     "Accept the offer from the landlord in src/home.py.",
     "We turned down the offer from the landlord in src/home.py."),
    ("Mira declined the retry wrapper in src/http.py.",
     "Add the retry wrapper in src/http.py.",
     "Mira declined the retry wrapper in src/http.py."),
    # an observation of the object is no instruction to change it
    ("We reviewed the old customer list in src/tasks.py.",
     "Delete the old customer list in src/tasks.py.",
     "We reviewed the old customer list in src/tasks.py."),
    # a positive choice licenses use, never another action on the chosen item
    ("We chose the local cache in src/app.py for the preview.",
     "Remove the local cache in src/app.py for the preview.",
     "Use the local cache in src/app.py for the preview."),
    ("We picked the nightly build in src/ci.py.",
     "Delete the nightly build in src/ci.py.",
     "Use the nightly build in src/ci.py."),
    # a phrasal verb keeps its own sense in a report
    ("The release was called off on Friday in src/news.py.",
     "The release was invoked on Friday in src/news.py.",
     "The release was called off on Friday in src/news.py."),
]


@pytest.mark.parametrize(("evidence", "altered", "faithful"), ALTERED)
def test_a_new_action_on_the_cited_object_is_refused(evidence, altered, faithful):
    anchor = _anchor(evidence)
    assert check_support(evidence, [evidence])
    assert not check_support(altered, [evidence])
    assert _map(evidence, altered, anchor)[0] is None
    assert not fold_text_support("ADD_DECISION", altered,
                                 [{"claim": evidence, "quote": evidence}])
    assert not _proposed(altered, evidence, anchor)
    assert check_support(faithful, [evidence])
    assert _map(evidence, faithful, anchor)[0] is not None


@pytest.mark.parametrize(("evidence", "claim"), [
    # the same action, also through a phrasal verb or a report of it
    ("Shut down the local queue in src/service.py.", "Stopped the local queue in src/service.py."),
    ("Roll back the payment update in src/billing.py.",
     "Revert the payment update in src/billing.py."),
    ("We rebooted the worker in src/jobs.py.", "Restart the worker in src/jobs.py."),
    ("Call off the release in src/news.py.", "Cancel the release in src/news.py."),
    # a positive choice or decision authorizes using the chosen item
    ("We chose the local cache in src/app.py.", "Use the local cache in src/app.py."),
    ("Ana chose the local cache in src/app.py.", "Use the local cache in src/app.py."),
    ("The team selected the nightly build in src/ci.py.", "Use the nightly build in src/ci.py."),
    ("We decided on a local cache for src/client.py.", "Use a local cache for src/client.py."),
    ("We opted for the new index in src/db.py.", "Use the new index in src/db.py."),
    ("The team voted for remote backups in src/jobs.py.", "Use remote backups in src/jobs.py."),
    ("We approved the new index in src/db.py.", "Keep the new index in src/db.py."),
    # unrelated present-tense sentences and ordinary rewordings
    ("The worker in src/jobs.py stops the queue.", "The worker in src/jobs.py halts the queue."),
    ("Delete the temp files in src/clean.py.", "Remove the temp files in src/clean.py."),
    ("The release was cancelled on Friday in src/news.py.",
     "The release was called off on Friday in src/news.py."),
])
def test_the_same_action_or_a_chosen_item_is_kept(evidence, claim):
    anchor = _anchor(evidence)
    assert check_support(claim, [evidence])
    assert _map(evidence, claim, anchor)[0] is not None


def test_cli_journey_refuses_the_reversed_command(tmp_path):
    source = "Roll back the data migration in src/tables.py immediately."
    accepted, bodies = _deliver(tmp_path / "exact", source, source)
    assert accepted and len(bodies) == 1 and source in bodies[0]
    faithful = "Revert the data migration in src/tables.py immediately."
    accepted, bodies = _deliver(tmp_path / "faithful", source, faithful)
    assert accepted and len(bodies) == 1 and faithful in bodies[0]
    _, bodies = _deliver(tmp_path / "reversed", source,
                         "Apply the data migration in src/tables.py immediately.")
    assert not bodies


def test_cli_journey_refuses_using_a_rejected_item(tmp_path):
    source = "We ruled out the new index in src/db.py."
    _, bodies = _deliver(tmp_path / "rejected", source, "Use the new index in src/db.py.")
    assert not bodies
    chosen = "We chose the new index in src/db.py."
    faithful = "Use the new index in src/db.py."
    accepted, bodies = _deliver(tmp_path / "chosen", chosen, faithful)
    assert accepted and len(bodies) == 1 and faithful in bodies[0]
    _, bodies = _deliver(tmp_path / "removed", chosen, "Remove the new index in src/db.py.")
    assert not bodies
