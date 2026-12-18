"""Only a settled replacement can supply a new recommendation."""

import pytest
from test_support_verb_forms import _anchor, _deliver, _map, _proposed

from aitopsy.policy.support import Evidence, check_support, fold_text_support


@pytest.mark.parametrize("opening", [
    "We tried to replace",
    "We tried to slowly replace",
    "We might decide to replace",
    "The team refused to replace",
    "We planned to replace",
    "We considered replacing",
    "They asked the architect to replace",
    "We would replace",
    "We did not replace",
    "We were asked whether to replace",
])
def test_an_option_under_consideration_does_not_authorize_its_use(opening):
    quote = f"{opening} copper with silver in src/palette.py."
    claim = "Use silver in src/palette.py."
    assert check_support(quote, [quote])
    assert not check_support(claim, [quote])
    assert _map(quote, claim, _anchor(quote))[0] is None
    assert not _proposed(claim, quote, _anchor(quote))
    assert not fold_text_support("ADD_DECISION", claim, [{"claim": claim, "quote": quote}])


@pytest.mark.parametrize("opening", [
    "We wanted to switch", "The lead declined to migrate",
    "The team proposed changing", "We thought about moving",
])
def test_an_unsettled_transition_cannot_become_a_recommendation(opening):
    quote = f"{opening} from copper to silver in src/palette.py."
    assert check_support(quote, [quote])
    assert not check_support("Use silver in src/palette.py.", [quote])


@pytest.mark.parametrize("quote,claim", [
    ("We replaced copper with silver in src/palette.py.", "Use silver in src/palette.py."),
    ("The lead replaced copper with silver in src/palette.py.", "Keep silver in src/palette.py."),
    ("The city bus was replaced by the airport shuttle in src/ride.py.",
     "Use the airport shuttle in src/ride.py."),
    ("We switched from copper to silver in src/palette.py.", "Use silver in src/palette.py."),
    ("We chose silver rather than copper for trim in src/palette.py.",
     "Use silver for trim in src/palette.py."),
    ("We now use paper instead of plastic for shipping in src/wrap.py.",
     "Use paper for shipping in src/wrap.py."),
    ("Use paper rather than foil for shipping in src/wrap.py.",
     "Use paper for shipping in src/wrap.py."),
])
def test_the_new_choice_can_be_used_with_its_own_scope(quote, claim):
    assert check_support(quote, [quote])
    assert check_support(claim, [quote])
    assert _map(quote, claim, _anchor(quote))[0] is not None
    assert not check_support(claim.replace(".py", "_other.py"), [quote])


@pytest.mark.parametrize("claim", [
    "Use foil for shipping in src/wrap.py.",
    "Use paper for cooking in src/wrap.py.",
    "Do not use paper for shipping in src/wrap.py.",
    "Use paper for shipping in src/other.py.",
])
def test_only_the_other_option_can_be_left_out(claim):
    quote = "Use paper instead of foil for shipping in src/wrap.py."
    assert not check_support(claim, [quote])


def test_a_clipped_option_cannot_hide_a_rejection():
    quote = "We declined to replace the old label with silver in src/palette.py."
    excerpt = "replace the old label with silver in src/palette.py."
    assert not check_support("Use silver in src/palette.py.", [Evidence(excerpt, context=quote)])


def test_a_separate_decision_can_confirm_the_suggestion():
    idea = "We tried to replace copper with silver in src/palette.py."
    order = "Use silver in src/palette.py."
    assert check_support(order, [idea, order])
    assert check_support(order, ["We agreed to replace copper with silver in src/palette.py."])


def test_a_shared_purpose_with_a_negative_instruction_stays_negative():
    quote = "Do not use foil instead of paper for shipping in src/wrap.py."
    assert check_support(quote, [quote])
    assert not check_support("Use foil for shipping in src/wrap.py.", [quote])


def test_the_command_follows_only_the_confirmed_choice(tmp_path):
    quote = "We replaced copper with silver in src/palette.py."
    claim = "Use silver in src/palette.py."
    accepted, kept = _deliver(tmp_path / "chosen", quote, claim)
    assert accepted and len(kept) == 1 and claim in kept[0]
    for i, opening in enumerate(("tried to", "declined to", "planned to")):
        source = f"We {opening} replace copper with silver in src/palette.py."
        _, dropped = _deliver(tmp_path / f"tentative{i}", source, claim)
        assert not dropped


@pytest.mark.parametrize("event", [
    "we reversed that decision",
    "the committee overturned the decision",
    "the original choice was rescinded",
    "that choice was later revoked",
])
def test_an_overturned_choice_only_survives_as_history(event):
    old = "We originally chose stone for src/paving.py"
    quote = f"{old}, but {event}."
    claim = "Use stone for src/paving.py."
    assert check_support(quote, [quote])
    assert check_support(old + ".", [quote])
    assert not check_support(claim, [quote])
    assert not fold_text_support("ADD_DECISION", claim, [{"claim": claim, "quote": quote}])


@pytest.mark.parametrize("action", [
    "turn on logging", "log in to the dashboard", "opt in to the daily report",
    "sign off on the policy", "turn off the reminders",
])
def test_refusal_covers_an_action_with_a_particle(action):
    start = f"We asked the team to {action} in src/app.py"
    quote = f"{start}, but the team declined."
    assert check_support(quote, [quote])
    assert check_support(start + ".", [quote])
    assert not check_support(action.capitalize() + " in src/app.py.", [quote])


@pytest.mark.parametrize("withdrawal", [
    "that requirement was waived", "this rule no longer applies",
    "that is no longer necessary", "that is no longer required",
])
def test_withdrawing_an_obligation_does_not_authorize_an_instruction(withdrawal):
    rule = "The staff were required to upload receipts in src/expenses.py"
    quote = f"{rule}, but {withdrawal}."
    assert check_support(quote, [quote])
    assert check_support(rule + ".", [quote])
    assert not check_support("Upload receipts in src/expenses.py.", [quote])


@pytest.mark.parametrize("quote,claim", [
    ("We chose stone for src/floor.py but reversed the increase in price.",
     "Use stone for src/floor.py."),
    ("We chose stone for src/floor.py and the client refused to change the order.",
     "Use stone for src/floor.py."),
    ("We asked the team to turn on logging and they did so in src/app.py.",
     "We asked the team to turn on logging and they did so in src/app.py."),
    ("I prefer using the local model over the cloud service for src/search.py.",
     "Use the local model for src/search.py."),
    ("Ari maintains src/index.py while Tao reviews it.", "Ari maintains src/index.py."),
])
def test_keep_other_choices_and_unrelated_actors(quote, claim):
    verdict = check_support(claim, [quote])
    assert verdict, verdict.describe()


@pytest.mark.parametrize("quote,wrong,faithful", [
    ("The team chose copper for roofs and silver for trim in src/builder.py.",
     "Use silver for roofs in src/builder.py.", "Use copper for roofs in src/builder.py."),
    ("We chose the shared cache for the API and the local cache for the workers in src/db.py.",
     "Use the local cache for the API in src/db.py.",
     "Use the local cache for the workers in src/db.py."),
    ("We use SQLite locally and MySQL on the server in src/config.py.",
     "Use SQLite on the server in src/config.py.", "Use MySQL on the server in src/config.py."),
    ("We ran 4 tests locally and 9 tests on CI in src/test.py.",
     "We ran 4 tests on CI in src/test.py.", "We ran 9 tests on CI in src/test.py."),
    ("We ran 4 tests locally and 9 tests on CI in src/test.py.",
     "We ran 9 tests locally in src/test.py.", "We ran 4 tests locally in src/test.py."),
    ("We filed 7 forms in person and 2 forms electronically in src/clerk.py.",
     "We filed 7 forms electronically in src/clerk.py.",
     "We filed 2 forms electronically in src/clerk.py."),
])
def test_a_context_is_part_of_the_choice_or_count(quote, wrong, faithful):
    assert check_support(quote, [quote])
    assert not check_support(wrong, [quote])
    assert check_support(faithful, [quote])
    assert not fold_text_support("ADD_DECISION", wrong, [{"claim": wrong, "quote": quote}])
    assert _map(quote, wrong, _anchor(quote))[0] is None


def test_a_revoked_choice_cannot_reach_the_reader(tmp_path):
    quote = "We chose bronze in src/alloy.py but later reversed that decision."
    _, bodies = _deliver(tmp_path / "overturned", quote, "Use bronze in src/alloy.py.")
    assert not bodies
    ok, bodies = _deliver(tmp_path / "history", quote, quote)
    assert ok and len(bodies) == 1


@pytest.mark.parametrize("option", [
    "shared cachet", "shared cache server", "shared cache for shipping",
    "shared cache for the production cluster",
])
def test_a_replacement_cannot_introduce_a_new_object_or_purpose(option):
    quote = "We replaced the old tool with the shared cache in src/db.py."
    wrong = f"Use the {option} in src/db.py."
    assert check_support("Use the shared cache in src/db.py.", [quote])
    assert not check_support(wrong, [quote])
    assert _map(quote, wrong, _anchor(quote))[0] is None
    assert not fold_text_support("ADD_DECISION", wrong, [{"claim": wrong, "quote": quote}])
