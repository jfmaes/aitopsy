"""Cross-sentence choices, and limits of evidence shared between clauses."""

import pytest
from test_support_verb_forms import _anchor, _deliver, _map, _proposed

from aitopsy.policy.support import Evidence, check_support, fold_text_support


@pytest.mark.parametrize("name,old,new", [
    ("index", "public", "private"),
    ("page", "visible", "hidden"),
    ("record", "private", "public"),
])
def test_an_option_under_discussion_is_not_the_final_decision(name, old, new):
    subject = f"the {name}"
    anchor = "in src/options.py."
    q = f"We considered making {subject} {old} {anchor} We chose to keep {subject} {new}."
    claim = f"We chose to keep {subject} {new} {anchor}"
    wrong = f"We chose to make {subject} {old} {anchor}"
    assert check_support(q, [q])
    assert check_support(claim, [q])
    assert _map(q, claim, _anchor(q))[0] is not None
    assert not check_support(wrong, [q])
    assert _map(q, wrong, _anchor(q))[0] is None
    assert not _proposed(wrong, q, _anchor(q))
    assert not fold_text_support("ADD_DECISION", wrong, [{"claim": wrong, "quote": q}])


def test_one_file_cannot_supply_the_other_files_choice():
    first = "We considered making the index public in src/options.py."
    last = "We chose to keep the index private in src/elsewhere.py."
    wrong = "We chose to keep the index private in src/options.py."
    assert not check_support(wrong, [first + " " + last])
    assert not check_support(wrong, [first, last])
    assert not check_support(wrong, [Evidence(first, context=first + " " + last)])
    assert check_support(last, [first + " " + last])


@pytest.mark.parametrize("noun", ["search", "logging", "billing"])
def test_a_second_action_with_its_own_environment_can_be_omitted(noun):
    q = f"We enabled {noun} in staging and kept it disabled in production in src/site.py."
    assert check_support(q, [q])
    assert check_support(f"We enabled {noun} in staging in src/site.py.", [q])
    assert not check_support(f"We enabled {noun} in production in src/site.py.", [q])
    assert not check_support(f"We enabled {noun} in src/site.py.", [q])


@pytest.mark.parametrize("verb", ["played", "trained", "sang"])
def test_times_after_a_number_is_not_an_action(verb):
    q = f"The team in src/tasks.py {verb} 3 times last week and {verb} 4 times this week."
    assert check_support(q, [q])
    assert check_support(f"The team in src/tasks.py {verb} 4 times this week.", [q])
    assert not check_support(f"The team in src/tasks.py {verb} 3 times this week.", [q])


def test_a_decision_about_the_same_file_reaches_the_reader(tmp_path):
    q = ("We considered making the index public in src/reader.py. "
         "We chose to keep the index private.")
    good = "We chose to keep the index private in src/reader.py."
    bad = "We chose to make the index public in src/reader.py."
    sent, items = _deliver(tmp_path / "accepted", q, good)
    assert sent and len(items) == 1 and good in items[0]
    _, items = _deliver(tmp_path / "discarded", q, bad)
    assert not items


def test_a_return_in_the_next_quoted_sentence_restores_the_original_choice(tmp_path):
    first = "We replaced Cedar with Maple in src/tree.py."
    back = "We switched back to Cedar."
    quote = f"{first} {back}"
    restored = "Use Cedar in src/tree.py."
    stale = "Use Maple in src/tree.py."
    assert check_support(quote, [quote])
    assert check_support(restored, [quote])
    assert not check_support(stale, [quote])
    assert not check_support(restored, [first])
    assert not check_support(restored, [Evidence(text=first, context=quote)])
    assert not check_support(restored, [first, Evidence(text=back, paraphrase=True)])
    assert not fold_text_support("ADD_DECISION", restored, [{"claim": restored, "quote": first}])
    assert fold_text_support("ADD_DECISION", restored, [{"claim": restored, "quote": quote}])
    assert not check_support(restored, [first, back])
    accepted, docs = _deliver(tmp_path / "restored", quote, restored)
    assert accepted and len(docs) == 1 and restored in docs[0]
    assert not _deliver(tmp_path / "stale", quote, stale)[1]


@pytest.mark.parametrize("later", [
    "We reverted the change.",
    "We considered switching back to Cedar.",
    "We did not switch back to Cedar.",
    "We might switch back to Cedar.",
    "Should we switch back to Cedar?",
    "We switched back to Ash.",
])
def test_an_undo_or_tentative_return_cannot_recommend_the_old_choice(later):
    first = "We replaced Cedar with Maple in src/tree.py."
    assert not check_support("Use Cedar in src/tree.py.", [f"{first} {later}"])


@pytest.mark.parametrize("event,action", [
    ("the librarian checks the record", "mail the form"),
    ("the owner signs the request", "open the gate"),
    ("the auditor checks the draft", "send the form"),
])
def test_command_after_a_prerequisite_has_its_own_object(event, action):
    q = f"After {event} {action} in src/requests.py by Friday."
    claim = f"{action.capitalize()} in src/requests.py by Friday."
    assert check_support(claim, [q])
    assert not check_support(claim.replace("Friday", "Monday"), [q])


@pytest.mark.parametrize("text", ["Please.", "Please just.", "Now.", "Always."])
def test_a_polite_fragment_does_not_name_an_action(text):
    from aitopsy.policy import support_intent, support_lex

    fragment = support_lex.analyse(text)
    q = support_lex.analyse("The team debated a request to move the shelf.", evidence=True)
    assert not support_intent.intent_shifts(fragment, q)


@pytest.mark.parametrize("verb", ["upload", "removal", "replacement"])
def test_a_noun_naming_a_proposal_remains_a_noun(verb):
    q = f"We discussed the {verb} of the file in src/store.py."
    action = {"removal": "Remove", "replacement": "Replace"}.get(verb, verb.capitalize())
    assert not check_support(f"{action} the file in src/store.py.", [q])


@pytest.mark.parametrize("event", [
    "Silk was replaced by Linen",
    "Linen replaced Silk",
    "we replaced Silk with Linen",
    "we switched from Silk to Linen",
])
def test_passive_past_use_only_applies_to_the_previous_selection(event):
    q = f"Silk was used in src/storage.py until {event}."
    good = "Use Linen in src/storage.py."
    assert check_support(good, [q])
    assert _map(q, good, _anchor(q))[0] is not None
    assert not check_support("Use Silk in src/storage.py.", [q])


@pytest.mark.parametrize("source,claim", [
    ("The editor checks the calendar twice weekly in src/team.py.",
     "Twice weekly the editor checks the calendar in src/team.py."),
    ("Close the request in src/team.py after 3 days of silence.",
     "After 3 days of silence, close the request in src/team.py."),
    ("Jo is the owner of the release. Kim is the owner of the build.",
     "Owner of the release: Jo."),
    ("With this setting enabled split src/jobs.py into groups.",
     "Split src/jobs.py into groups with this setting enabled."),
    ("Use both the primary key and the tenant ID in src/id.py.",
     "In src/id.py, use both the tenant ID and the primary key."),
])
def test_reordered_fields_times_and_lists_do_not_invent_proposals(source, claim):
    assert check_support(claim, [source])


@pytest.mark.parametrize("event", [
    "we tried to replace Silk with Linen",
    "we refused to replace Silk with Linen",
    "we considered replacing Silk with Linen",
    "we voted against replacing Silk with Linen",
])
def test_a_historical_use_and_a_proposal_do_not_settle_a_replacement(event):
    q = f"Silk was used in src/storage.py until {event}."
    assert not check_support("Use Linen in src/storage.py.", [q])


def test_a_report_of_past_use_still_gives_no_command():
    q = "Silk was used in src/storage.py for several years."
    assert not check_support("Use Silk in src/storage.py.", [q])
