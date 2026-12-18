"""An extra cited verb should not trigger another pass over every slot."""

from collections import Counter

from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_main_clause as clause
from aitopsy.policy import support_predicates as predicates
from aitopsy.policy import support_slots as slots
from aitopsy.policy.support import check_support


def test_repeated_objects_do_not_multiply_the_clause_reads(monkeypatch):
    visits = Counter()
    read_head = predicates._head

    def track(sentence, sequence, index):
        visits[sentence] += 1
        return read_head(sentence, sequence, index)

    monkeypatch.setattr(predicates, "_head", track)
    records = ", ".join(
        f"the newly signed record{i} for registered member{i} in src/users{i}.py"
        for i in range(80)
    )
    text = f"We reviewed {records} on Thursday."
    assert check_support(text.replace(" on Thursday", ""), [text])
    assert not check_support(text.replace(" on Thursday", ""), [text.replace(
        " on Thursday", " by Thursday")])
    slots = sum(len(predicates._role_slots(s)) for s in visits)
    assert 0 < sum(visits.values()) <= 10 * slots


def test_a_coordinated_subject_is_shared_only_for_grounding():
    sentence = lex.analyse(
        "The vendor manager and the account officer review the documents.",
        evidence=True,
    )
    verb = next(p.verb for p in predicates.predicates(sentence)
                if sentence.tokens[p.verb.index].text == "review")
    assert lex.stem("manager") in predicates._grounds(sentence, verb)
    assert lex.stem("officer") in predicates._grounds(sentence, verb)
    other = lex.analyse("When the manager calls, the officer archives the records.",
                        evidence=True)
    main = next(p.verb for p in predicates.predicates(other)
                if other.tokens[p.verb.index].text == "archives")
    assert lex.stem("manager") not in predicates._grounds(other, main)


def test_a_long_rule_builds_its_vocabulary_once_per_half(monkeypatch):
    sizes = []
    read = clause._says

    def track(sentence, half):
        sizes.append(len(half))
        return read(sentence, half)

    monkeypatch.setattr(clause, "_says", track)
    text = ("When the branch opens, review the list of "
            + "stores and " * 256 + "warehouses.")
    source = lex.analyse(text, evidence=True)
    terms = slots.Vocabulary.of((source,))
    assert clause.borrowed(lex.analyse(text), source, terms) is None
    assert len(sizes) <= 4
