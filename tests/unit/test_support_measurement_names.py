"""An abbreviated name identifies its source, including when a quantity changes position."""

import pytest
from test_support_verb_forms import _deliver

from aitopsy.policy.support import check_support, fold_text_support


@pytest.mark.parametrize(("description", "short", "wrong"), [
    ("regional incident review committee", "RIRC", "CTO"),
    ("financial performance review committee", "FPRC", "SEC"),
    ("quality assurance", "QA", "QUA"),
    ("regional operations", "RO", "ROP"),
    ("return on investment", "ROI", "ROIT"),
    ("time to live", "TTL", "TTLI"),
    ("proof of concept", "POC", "PRO"),
    ("production", "PROD", "PR"),
    ("development", "DEV", "DE"),
    ("sandbox", "sandbox", "SAN"),
])
def test_use_the_initials_or_an_established_environment(description, short, wrong):
    template = "Confirm the {} record in src/jobs.py before publishing it."
    evidence = template.format(description)
    assert check_support(template.format(short), [evidence])
    assert not check_support(template.format(wrong), [evidence])


@pytest.mark.parametrize("subject", ["cache layer", "cache", "session store"])
@pytest.mark.parametrize("name", ["GPU", "RAM", "CEO", "OPS", "XYZ"])
def test_duration_can_label_expiry_only(subject, name):
    evidence = f"The {subject} in src/db.py expires entries after 90 seconds."
    claim = f"The {subject.split()[0]} TTL in src/db.py is 90 seconds."
    assert check_support(claim, [evidence])
    wrong = claim.replace("TTL", name)
    assert not check_support(wrong, [evidence])
    assert not fold_text_support("ADD_DECISION", wrong, [{"claim": evidence, "quote": evidence}])
    for changed in ("measures", "processes", "refreshes"):
        assert not check_support(claim, [evidence.replace("expires", changed)])


@pytest.mark.parametrize(("event", "amount"), [
    ("writes pages of 32 KB", "32 KB"),
    ("deletes entries after 30 seconds", "30 seconds"),
    ("expires entries after 5 requests", "5 requests"),
    ("checks sessions every 30 seconds", "30 seconds"),
    ("archives records after 30 seconds and expires them after 45 seconds", "30 seconds"),
])
def test_expiration_is_not_an_unrelated_value(event, amount):
    source = f"The data store in src/db.py {event}."
    assert not check_support(f"The data TTL in src/db.py is {amount}.", [source])


@pytest.mark.parametrize(("source", "good", "wrong"), [
    ("The cache layer in src/db.py expires entries after 90 seconds.",
     "The cache TTL in src/db.py is 90 seconds.",
     "The cache RAM in src/db.py is 90 seconds."),
    ("Notify the regional incident review committee in src/log.py.",
     "Notify the RIRC in src/log.py.", "Notify the CTO in src/log.py."),
])
def test_approval_preserves_the_named_measurement(tmp_path, source, good, wrong):
    accepted, bodies = _deliver(tmp_path / "correct", source, good)
    assert accepted and len(bodies) == 1 and good in bodies[0]
    assert not _deliver(tmp_path / "other", source, wrong)[1]
