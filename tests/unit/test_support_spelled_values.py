"""Abbreviations cannot replace literal spellings or supply an unstated name."""

import pytest
from test_support_verb_forms import _deliver

from aitopsy.policy import support_abbreviations as names
from aitopsy.policy.support import check_support, fold_text_support

_CASES = [
    ("reverse", "Notify the RO team in src/report.py after signoff.",
     "Notify the regional operations team in src/report.py after signoff."),
    ("reversecommittee", "The RIRC approved the request in src/cases.py.",
     "The remote infrastructure retention committee approved the request in src/cases.py."),
    ("single", "Enter `MFA` as the title in src/account.py.",
     "Enter `multi factor authentication` as the title in src/account.py."),
    ("cache", "Set the display name to \"API\" in src/account.py.",
     "Set the display name to \"application programming interface\" in src/account.py."),
    ("key", "The setting in src/policy.py is `single sign-on`.",
     "The setting in src/policy.py is `SSO`."),
    ("file", "Open MFA.md in src/docs.py for the setup steps.",
     "Open multi factor authentication.md in src/docs.py for the setup steps."),
    ("var", "The config.MFA option in src/test.py is enabled.",
     "The config.multi factor authentication option in src/test.py is enabled."),
    ("alias", "The first approval office (FAO) reviews cases in src/jobs.py.",
     "The financial accounting office (FAO) reviews cases in src/jobs.py."),
    ("alias2", "Use the FO in src/team.py for all these requests.",
     "Use the field office (FO) in src/team.py for all these requests."),
    ("multiple", "Manual file access (MFA) is disabled in src/b.py. "
     "Multi factor authentication (MFA) is mandatory.",
     "Multi factor authentication is disabled in src/b.py."),
    ("collision", "The support operations (SO) team manages the archive in src/job.py.",
     "The sales operations team manages the archive in src/job.py."),
    ("literal", "Emit the string 'API' when calling src/ui.py.",
     "Emit the string 'application programming interface' when calling src/ui.py."),
    ("direct", "Set the source label for src/example.py to SSO.",
     "Set the source label for src/example.py to single sign-on."),
    ("mttr", "We track MTTR for errors in src/reader.py.",
     "We track mean time to restore for errors in src/reader.py."),
    ("stand", "Use the `MFA` setting for every account in src/account.py.",
     "Use the `manual file access` setting for every account in src/account.py."),
]


@pytest.mark.parametrize(("name", "source", "change"), _CASES, ids=[c[0] for c in _CASES])
def test_literal_or_ambiguous_names_stay_as_written(name, source, change):
    assert check_support(source, [source])
    assert not check_support(change, [source])
    assert not fold_text_support("ADD_DECISION", change, [{"claim": source, "quote": source}])


@pytest.mark.parametrize(("full", "short"), [
    ("the regional operations team", "the RO team"),
    ("the remote infrastructure retention committee", "the RIRC"),
    ("the service desk", "the SD"),
    ("mean time to recovery", "MTTR"),
])
def test_shortening_a_cited_name_is_still_supported(full, short):
    sentence = "The office tracks {} in src/monitor.py."
    assert check_support(sentence.format(short), [sentence.format(full)])


def test_quote_defines_an_expansion():
    assert check_support("The regional operations team approves edits in src/manual.py.",
                         ["The regional operations (RO) team approves edits in src/manual.py."])
    exact = "Use the room key in src/test.py."
    assert names.canonical(exact, [exact]) == exact


def test_definition_walk_is_bounded(monkeypatch):
    sizes = []
    original = names.words

    def counted(text):
        sizes.append(len(text))
        return original(text)

    monkeypatch.setattr(names, "words", counted)
    paragraph = "The remote oversight council (ROC) met. " * 1200
    assert names.definitions(paragraph) == {"ROC": {("remote", "oversight", "council")}}
    assert sum(sizes) < 10 * len(paragraph)
    assert not names.definitions("(" + "A" * 8000 + "!")


@pytest.mark.parametrize("index", [1, 2, 3, 5])
def test_the_cli_keeps_the_literal_on_every_copy(tmp_path, index):
    _, quote, rewrite = _CASES[index]
    accepted, original = _deliver(tmp_path / "source", quote, quote)
    assert accepted and len(original) == 1
    assert not _deliver(tmp_path / "altered", quote, rewrite)[1]
