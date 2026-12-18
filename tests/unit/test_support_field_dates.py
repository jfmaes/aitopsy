"""A file citation after several fields does not make their separate dates one condition."""

import pytest

from aitopsy.policy.support import check_support


@pytest.mark.parametrize(("evidence", "statement", "wrong"), [
    ("Deadline: Friday. Launch: Monday", "Deadline: Friday", "Deadline: Monday"),
    ("Handover: Monday. Inspection: Thursday", "Handover: Monday", "Handover: Thursday"),
    ("The opening is Tuesday. The review is Friday", "The opening is Tuesday",
     "The opening is Friday"),
])
def test_another_field_can_supply_the_file_but_not_its_date(
    evidence: str, statement: str, wrong: str,
) -> None:
    path = " in src/calendar.py."
    assert not check_support(wrong + path, [evidence + path])
    verdict = check_support(statement + path, [evidence + path])
    assert verdict, verdict.describe()


@pytest.mark.parametrize(("evidence", "statement"), [
    ("Deadline: by Friday. Launch: Monday", "Deadline: after Friday"),
    ("The inspection is on Friday. The launch is on Monday", "The inspection is on Monday"),
    ("Review: sign the form by Friday. Launch: Monday", "Review: sign the form"),
    ("The report is due on Monday. The release is ready", "The report is due"),
])
def test_a_field_must_still_keep_its_own_time(evidence: str, statement: str) -> None:
    path = " in src/calendar.py."
    assert not check_support(statement + path, [evidence + path])


@pytest.mark.parametrize("separator", [" | ", "; ", " / ", ", ", " — ", " • ", "\t", " · "])
@pytest.mark.parametrize("suffix", [".", " in src/calendar.py."])
def test_a_compact_row_can_be_quoted_alone(separator: str, suffix: str) -> None:
    evidence = "Opening: Monday" + separator + "Cutoff: Thursday" + suffix
    for correct, wrong in (("Opening: Monday", "Opening: Thursday"),
                           ("Cutoff: Thursday", "Cutoff: Monday")):
        assert not check_support(wrong + suffix, [evidence])
        verdict = check_support(correct + suffix, [evidence])
        assert verdict, verdict.describe()


def test_a_name_is_not_subject_to_the_next_fields_deadline() -> None:
    path = " in src/calendar.py."
    assert check_support("Owner: Ana" + path, ["Owner: Ana | Handover: Thursday" + path])


@pytest.mark.parametrize("separator", [" | ", "; ", " / ", " — ", "\t"])
@pytest.mark.parametrize("time_first", [False, True])
def test_a_clock_field_can_share_a_file_with_a_contact(separator: str, time_first: bool) -> None:
    path = " in src/calendar.py."
    at, who = "Briefing: 14:25", "Chair: Alex"
    quote = separator.join((at, who) if time_first else (who, at)) + path
    assert check_support(at + path, [quote])
    assert check_support(who + path, [quote])
    for wrong in ("Chair: 14:25", "Briefing: 15:25", "Briefing: after 14:25"):
        assert not check_support(wrong + path, [quote])
    assert not check_support(at + " in src/other.py.", [quote])


@pytest.mark.parametrize(("evidence", "statement"), [
    ("Review: by Friday | Release: Tuesday", "Review: Friday"),
    ("Review: by Friday | Release: Tuesday", "Review: after Friday"),
    ("Sign: Tuesday at 7pm | Send: Thursday", "Sign: Tuesday"),
    ("Record: Monday | Notice: Thursday after sunset", "Notice: Thursday"),
    ("Owner: Ana | Handover: Thursday", "Handover: Monday"),
    ("Back up on Monday | Cutoff: Thursday", "Back up"),
])
def test_a_compact_row_cannot_lose_or_change_its_own_time(evidence: str, statement: str) -> None:
    path = " in src/calendar.py."
    assert not check_support(statement + path, [evidence + path])
