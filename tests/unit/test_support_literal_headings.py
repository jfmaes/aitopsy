"""An attribution and a label need the right local wording."""

import pytest

from aitopsy.policy.support import Evidence, check_support, fold_text_support


@pytest.mark.parametrize("lead", [
    "Thirty instructions per ", "Report 8 reviews per ", "We permit 20 approvals per ",
    "Count decisions per ", "Track notes per ", "Median comments per ",
    "The total number of recommendations per ", "Record the findings per ",
    "Allow two configurations per ", "On Monday, 20 notes per ",
    "Policy: calculate the instructions per ", "Review the last ten decisions per ",
    "Measure approvals per ", "Rule 2: three comments per ",
])
@pytest.mark.parametrize("command", ["check", "compare"])
def test_counted_source_words_are_still_rates(lead, command):
    tail = f"API — {command} the figures in src/records.py before publishing."
    full = lead + tail
    assert check_support(full, [full])
    assert not check_support(tail, [Evidence(tail, context=full, offset=len(lead))])


@pytest.mark.parametrize("lead", [
    "Rule 3 guidance per ", "Section 10: instructions per ",
    "In src/prep.py, revised guidance per ", "On 2026-03-19, published notes per ",
    "In the draft, see the instructions per ", "As per ",
])
def test_a_document_number_or_issue_date_is_separate(lead):
    part = "QA — compare the figures in src/records.py before publishing."
    assert check_support(part, [Evidence(part, context=lead + part, offset=len(lead))])


@pytest.mark.parametrize("template", [
    "Set the text: {} on the badge in src/app.py.",
    "The menu must display {} on this option in src/app.py.",
    "Enter the caption: {} in src/app.py.",
    "The button shows {} in src/app.py.",
    "The tab should read {} in src/app.py.",
    "The tooltip displays {} in src/app.py.",
])
def test_a_displayed_spelling_cannot_be_substituted(template):
    a, b = template.format("SSO"), template.format("single sign-on")
    for said, cited in ((a, b), (b, a)):
        assert check_support(cited, [cited])
        assert not check_support(said, [cited])
        assert not fold_text_support("ADD_DECISION", said, [{"quote": cited, "claim": cited}])


@pytest.mark.parametrize("template", [
    "The menu supports {} in src/app.py.",
    "Enable {} in src/app.py for the user interface.",
    "Note: {} is supported in src/app.py.",
])
def test_the_feature_remains_an_ordinary_term(template):
    short, long = template.format("SSO"), template.format("single sign-on")
    assert check_support(short, [long])
    assert check_support(long, [short])


@pytest.mark.parametrize("lead", [
    "As agreed, we renamed `load_lines` per ", "Patch: fix `input_mode` per ",
    "Clean up: removed `skip_test` per ", "After review, updated `calendar.use` per ",
    "Changed `--dry-run` per ",
])
def test_an_edit_to_a_named_setting_can_credit_its_source(lead):
    part = "QA — src/validation.py checks the records during the preview."
    quote = Evidence(part, context=lead + part, offset=len(lead))
    assert check_support(part, [quote])
    assert not check_support(part.replace("QA", "HR"), [quote])
    assert not check_support(part.replace("checks", "overwrites"), [quote])


@pytest.mark.parametrize("lead", [
    "Totals: report `daily_quota` per ", "Growth in `new_members` per ",
    "Track `read_ops` per ", "We counted `outgoing_bytes` per ",
    "Updated 20 `input_files` per ", "20 changes to `batch_limit` per ",
    "We updated the display and measured `queue_depth` per ",
])
def test_a_named_measurement_is_not_an_attribution(lead):
    part = "VM — src/validation.py checks the records during the preview."
    assert not check_support(part, [Evidence(part, context=lead + part, offset=len(lead))])


@pytest.mark.parametrize("lead", [
    "We updated the general setting `find_default` per ",
    "The team selected the export flag `record.hash` per ",
    "We deployed project-wide `clean_build` per ",
    "We renamed `old_tag` to `new_tag` per ",
])
def test_the_edited_identifier_can_have_modifiers(lead):
    part = "QA — src/data.py retains the logs for the current import."
    quoted = Evidence(part, context=lead + part, offset=len(lead))
    assert check_support(part, [quoted])
    assert not check_support(part.replace("QA", "HR"), [quoted])
    assert not check_support(part.replace("retains", "deletes"), [quoted])


@pytest.mark.parametrize("lead", [
    "The bot displayed the quantity `msg_count` per ",
    "We counted outgoing `event_names` per ",
    "We logged event totals `total_bytes` per ",
    "We printed upload costs `amount_spent` per ",
    "We copied four `digest_rows` per ",
])
def test_reading_a_metric_does_not_make_it_an_edited_object(lead):
    part = "VM — src/data.py retains the logs for the current import."
    assert not check_support(part, [Evidence(part, context=lead + part, offset=len(lead))])
