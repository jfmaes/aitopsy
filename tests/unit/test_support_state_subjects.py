"""An abbreviated setting or an unchanged main clause still names its own state."""

import pytest
from test_support_verb_forms import _deliver

from aitopsy.policy.support import Evidence, check_support, verbatim_assertion

NAMES = (
    ("time to live", "TTL"),
    ("central processing unit", "CPU"),
    ("network interface card", "NIC"),
    ("quality assurance", "QA"),
    ("access control list", "ACL"),
    ("test driven development", "TDD"),
)


@pytest.mark.parametrize(("name", "short"), NAMES)
def test_name_of_the_setting(name, short):
    source = f"Disable the {name} check in src/policy.py."
    claim = f"Disable the {short} check in src/policy.py."
    assert check_support(source, [source])
    assert check_support(claim, [source])
    assert not verbatim_assertion(claim, [Evidence(source)])
    for altered in (
        claim.replace(short, "XYZ"),
        claim.replace(short, "GPU" if short != "CPU" else "QA"),
        claim.replace("Disable", "Enable"),
        claim.replace("check", "override"),
    ):
        assert not check_support(altered, [source])


@pytest.mark.parametrize("description", [
    "the clerk tested", "we examined", "that operators checked",
    "the team reviewed on Monday", "that we reviewed on Monday",
])
@pytest.mark.parametrize("prefix", ["The ", "In staging, the "])
def test_state_belongs_to_the_main_subject(description, prefix):
    source = f"{prefix}reports {description} stopped on Thursday in src/audit.py."
    claim = f"{prefix}reports stopped on Thursday in src/audit.py."
    assert check_support(source, [source])
    assert check_support(claim, [source])
    assert not verbatim_assertion(claim, [Evidence(source)])
    for altered in (
        claim.replace("stopped", "started"), claim.replace("stopped", "never stopped"),
        claim.replace("reports", "exports"), claim.replace("Thursday", "Monday"),
    ):
        assert not check_support(altered, [source])
    part = Evidence(source[source.index(description):], context=source)
    assert not check_support(claim, [part])
    assert not check_support(claim, [Evidence(source, paraphrase=True), part])


@pytest.mark.parametrize(("source", "claim", "wrong"), [
    ("Disable the network interface card check in src/policy.py.",
     "Disable the NIC check in src/policy.py.", "Disable the CPU check in src/policy.py."),
    ("The reports we examined stopped on Thursday in src/audit.py.",
     "The reports stopped on Thursday in src/audit.py.",
     "The reports started on Thursday in src/audit.py."),
])
def test_deliver_the_shorter_form_only_when_supported(tmp_path, source, claim, wrong):
    accepted, bodies = _deliver(tmp_path / "short", source, claim)
    assert accepted and len(bodies) == 1 and claim in bodies[0]
    assert not _deliver(tmp_path / "changed", source, wrong)[1]
