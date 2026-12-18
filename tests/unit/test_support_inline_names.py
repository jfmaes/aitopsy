"""An explicitly defined term and the full name of a body can be shortened in prose."""

from __future__ import annotations

import pytest
from test_support_verb_forms import _anchor, _deliver, _map

from aitopsy.policy import support_abbreviations as ab
from aitopsy.policy.support import check_support, fold_text_support

CASES = [
    ("Request sign-off from the Architecture Review Board for changes in src/schema.py.",
     "Request sign-off from the ARB for changes in src/schema.py.",
     "Request sign-off from the ARC for changes in src/schema.py."),
    ("Enforce the release freeze window (RFW) before merging into src/deploy.py.",
     "Enforce the RFW before merging into src/deploy.py.",
     "Enforce the RFQ before merging into src/deploy.py."),
    ("The Account Review Committee approved the invoice in src/billing.py.",
     "The ARC approved the invoice in src/billing.py.",
     "The Audit Review Committee approved the invoice in src/billing.py."),
    ("The weekly release review (WRR) starts on Friday in src/calendar.py.",
     "The WRR starts on Friday in src/calendar.py.",
     "The weekly report review starts on Friday in src/calendar.py."),
    ("Keep the file copy queue (FCQ) enabled in src/archive.py.",
     "Keep the file copy queue enabled in src/archive.py.",
     "Keep the FCQ disabled in src/archive.py."),
    ("The release owner approved the remote file watcher (RFW) in src/release.py.",
     "The release owner approved the RFW in src/release.py.",
     "The RFW approved the release owner in src/release.py."),
    ("Use the RFW (release freeze window) in src/cache.py before deployment.",
     "Use the release freeze window in src/cache.py before deployment.",
     "Use the remote file watcher in src/cache.py before deployment."),
    ("Disable the new access bridge (NAB) in src/gate.py before publishing.",
     "Disable the NAB in src/gate.py before publishing.",
     "Enable the NAB in src/gate.py before publishing."),
    ("The Office of Financial Operations signs the register in src/audit.py.",
     "The OFO signs the register in src/audit.py.",
     "The CFO signs the register in src/audit.py."),
    ("The Digital Archive Council rejected the transfer in src/report.py.",
     "The DAC rejected the transfer in src/report.py.",
     "The DAC accepted the transfer in src/report.py."),
]


@pytest.mark.parametrize(("source", "shorter", "changed"), CASES)
def test_name_changes_only_the_reference(source, shorter, changed):
    assert check_support(source, [source])
    assert not check_support(changed, [source])
    assert check_support(shorter, [source])
    assert fold_text_support("ADD_DECISION", shorter, [{"claim": source, "quote": source}])
    assert _map(source, shorter, _anchor(source))[0] is not None
    assert _map(source, changed, _anchor(source))[0] is None


@pytest.mark.parametrize(("source", "proposed"), [
    ("Use the access review block in src/entry.py.", "Use the ARB in src/entry.py."),
    ("Require the Quality Assurance Board in src/check.py.", "Require the QA in src/check.py."),
    ("Do not use the report finder service (RFS) in src/doc.py.", "Use the RFS in src/doc.py."),
    ("Set the exact label to 'Architecture Review Board'.", "Set the exact label to 'ARB'."),
    ("Set the label Architecture Review Board.", "Set the label ARB."),
    ("Set the identifier report finder service (RFS).", "Set the identifier RFS."),
    ("Keep the retry status key (RSK) at 5.", "Keep the RSK at 3."),
    ("The Random User Committee received the form.", "The RUC sent the form."),
])
def test_unrelated_or_literal_references_stay_unchanged(source, proposed):
    assert ab.canonical(proposed, [source]) in (None, proposed)
    assert not check_support(proposed, [source])


@pytest.mark.parametrize(("source", "shorter", "changed"), CASES[:2])
def test_the_cli_retains_the_reference_and_its_original_source(tmp_path, source, shorter, changed):
    accepted, bodies = _deliver(tmp_path / "short", source, shorter)
    assert accepted and len(bodies) == 1 and shorter in bodies[0]
    assert not _deliver(tmp_path / "other", source, changed)[1]


@pytest.mark.parametrize("quotes", [
    ["The Architecture Review Board signed the notice in src/letter.py.",
     "Here ARB means the asset renewal board (ARB)."],
    ["The Architecture Review Board signed the notice in src/letter.py.",
     "The Asset Renewal Board published the notice in src/letter.py."],
    ["The asset renewal board (ARB) signed the notice in src/letter.py.",
     "The annotation reading brief (ARB) was published in src/letter.py."],
])
def test_competing_expansions_cannot_name_an_actor(quotes):
    assert not check_support("The ARB signed the notice in src/letter.py.", quotes)
    assert check_support(quotes[0], quotes)
