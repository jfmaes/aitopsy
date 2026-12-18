"""An action under discussion is neither authorized nor complete."""

import pytest
from test_support_verb_forms import _anchor, _deliver, _map, _proposed

from aitopsy.policy.support import Evidence, check_support, fold_text_support


@pytest.mark.parametrize("quote,claim", [
    ("The meeting is about moving the account in src/pay.py.",
     "We authorized moving the account in src/pay.py."),
    ("The agenda is about bringing the review forward in src/meet.py.",
     "We approved bringing the review forward in src/meet.py."),
    ("The committee considered moving the office in src/site.py.",
     "The committee moved the office in src/site.py."),
    ("They discussed delaying the launch on Monday in src/line.py.",
     "They delayed the launch on Monday in src/line.py."),
    ("We proposed extending the lease in src/house.py.",
     "We extended the lease in src/house.py."),
    ("The board debated lowering the limit in src/office.py.",
     "The board lowered the limit in src/office.py."),
    ("The editor suggested rescheduling the call in src/work.py.",
     "The editor rescheduled the call in src/work.py."),
    ("We thought about repainting the door in src/building.py.",
     "We repainted the door in src/building.py."),
    ("The panel weighed reducing the price in src/rates.py.",
     "The panel reduced the price in src/rates.py."),
    ("We discussed updating the contract and updated the offer in src/quotes.py.",
     "We updated the contract in src/quotes.py."),
    ("We explored moving the deadline in src/terms.py.",
     "We moved the deadline in src/terms.py."),
    ("We considered closing the branch and moving the team in src/org.py.",
     "We moved the team in src/org.py."),
    ("We considered temporarily closing the branch in src/org.py.",
     "We temporarily closed the branch in src/org.py."),
    ("We discussed updating the shop in src/ops.py.",
     "We authorized updating the shop in src/ops.py."),
])
def test_discussion_cannot_promote_an_action(quote, claim):
    assert check_support(quote, [quote])
    assert not check_support(claim, [quote])
    assert not check_support(claim, [quote], summary=True)
    assert _map(quote, claim, _anchor(quote))[0] is None
    assert not fold_text_support("ADD_DECISION", claim, [{"claim": claim, "quote": quote}])
    assert not _proposed(claim, quote, _anchor(quote))


@pytest.mark.parametrize("quote,claim", [
    ("We discussed extending the deadline and extended the deadline in src/plan.py.",
     "We extended the deadline in src/plan.py."),
    ("We considered closing the branch and then closed the branch in src/shop.py.",
     "We closed the branch in src/shop.py."),
    ("The team discussed closing the branch in src/plan.py on Tuesday.",
     "The team discussed closing the branch in src/plan.py."),
    ("We finished moving the office in src/site.py.", "We moved the office in src/site.py."),
    ("Max is allergic to peanuts and works on src/team.py.", "Max works on src/team.py."),
    ("Ravi listens to customers and works on src/help.py.", "Ravi works on src/help.py."),
])
def test_keep_genuine_observations_and_shorter_discussion(quote, claim):
    verdict = check_support(claim, [quote])
    assert verdict, verdict.describe()


def test_a_clipped_gerund_cannot_prove_completion():
    sentence = "The board discussed extending the trial in src/trial.py."
    excerpt = Evidence("extending the trial in src/trial.py.", context=sentence)
    assert not check_support("The board extended the trial in src/trial.py.", [excerpt])


def test_a_planned_test_run_has_no_result():
    assert not check_support("Tests passed in src/verify.py.",
                             ["We hope to run and pass tests in src/verify.py."])


def test_discussion_and_result_in_the_reader(tmp_path):
    quote = "The team discussed delaying the launch on Monday in src/plan.py."
    claim = "The team delayed the launch on Monday in src/plan.py."
    _, dropped = _deliver(tmp_path / "altered", quote, claim)
    assert not dropped
    ok, bodies = _deliver(tmp_path / "source", quote, quote)
    assert ok and len(bodies) == 1 and quote in bodies[0]
