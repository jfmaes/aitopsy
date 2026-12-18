"""Search words, ranking, snippets and honest tiers (pure functions, no state)."""

from __future__ import annotations

from aitopsy.domain.evidence import AuthorKind, SpanRef
from aitopsy.domain.policy import PrivacyLane
from aitopsy.embedding.fts5_bm25 import Fts5Bm25Embedder, fts5_match, search_terms, tokenize
from aitopsy.evidence.projection import ResolvedSpan
from aitopsy.mcp.knowledge import Doc, grade, shown_tiers
from aitopsy.mcp.search import informative, present, rank_docs


def _doc(source: str, ident: str, kind: str, title: str, text: str) -> Doc:
    return Doc(source, ident, kind, title, text, 1, 0)


def test_search_words_split_identifiers_and_fold_unicode() -> None:
    assert search_terms("See src/item_rollover.py, Café and 注文確認!") == [
        "see", "src", "item", "rollover", "py", "cafe", "and", "注文確認"]
    assert search_terms("CAFÉ") == search_terms("café") == ["cafe"]
    assert fts5_match('item_rollover "café" OR x*') == \
        '"item" OR "rollover" OR "café" OR "or" OR "x"'
    assert informative("What is the item_rollover?") == ["item", "rollover"]
    # the embedder keeps its own frozen tokens, so stored vectors stay valid
    assert tokenize("src/item_rollover.py Café") == ["src", "item_rollover", "py", "caf"]
    assert Fts5Bm25Embedder().fingerprint() == Fts5Bm25Embedder().fingerprint()


SUMMARY = """Episodes distilled: 3 (bucket: general_dev)

- [unknown/work] Review cobalt cache
- [unknown/work] Review cobalt reporter

## Key Decisions

- Limit simultaneous cobalt tasks in src/cobalt_cache.py to 10 during cold startup.
- Write the cobalt summary to an atomic temporary file in src/cobalt_reporter.py.
"""
ATOMIC = "Limit simultaneous cobalt tasks in src/cobalt_cache.py to 10 during cold startup."


def test_atomic_decision_outranks_a_summary_repeating_it() -> None:
    docs = [_doc("kb", "ar_mm_1", "memory_map", "Memory map - team0", SUMMARY),
            _doc("kb", "ar_2", "knowledge_doc", ATOMIC, ATOMIC),
            _doc("kb", "ar_3", "knowledge_doc", "Write the cobalt summary",
                 "Write the cobalt summary in src/cobalt_reporter.py.")]
    assert [d.id for d in rank_docs(docs, "cobalt cache")] == ["ar_2", "ar_mm_1", "ar_3"]


def test_terms_on_one_line_beat_matches_scattered_over_sections() -> None:
    scattered = ("The cobalt importer reads rows.\n\n## Notes\n\nA cache warms nightly.\n\n"
                 "## More\n\nThe cobalt team owns the cache directory and the cobalt cache "
                 "keys are documented elsewhere for cobalt and cache owners.")
    docs = [_doc("kb", "ar_mm_wide", "memory_map", "Overview", scattered),
            _doc("kb", "ar_wide", "knowledge_doc", "Notes", scattered.replace(
                "the cobalt cache keys", "the keys")),
            _doc("kb", "ar_exact", "knowledge_doc", "Pool", "Size the cobalt cache to 64 MB.")]
    assert rank_docs(docs, "cobalt cache")[0].id == "ar_exact"


def test_canonical_keeps_precedence_only_when_about_as_relevant() -> None:
    canon = _doc("canonical", "repo/logo.svg", "canonical_doc", "Nightjar logo",
                 "- text: Nightjar logo")
    chat = _doc("kb", "ar_x", "knowledge_doc", "Spring theme",
                "The nightjar logo uses a red balloon for the spring theme.")
    assert rank_docs([chat, canon], "Nightjar logo and theme")[0].source == "canonical"
    weak = _doc("canonical", "repo/readme.md", "canonical_doc", "Readme", "Nightjar notes.")
    assert rank_docs([weak, chat], "nightjar logo spring theme")[0].source == "kb"


def test_snippet_starts_at_the_answer_and_names_its_tier() -> None:
    body = ("# [chat_extract 2026-03] Timeout\n\n[Provenance: source_type=chat_extract | "
            "project=p | evidence_date=2026-03-01 | harness=claude_code]\n\n"
            "An unrelated opening line.\n\nThe pool timeout in src/cache.py is 75 seconds.\n")
    hit = {"source": "kb", "id": "ar_1", "title": "Timeout", "text": body, "span_ref": None,
           "lane": PrivacyLane.LOCAL_ONLY, "status": "current", "authority": "chat_extract",
           "kind": "knowledge_doc", "citations": []}
    (item,) = present([hit], "pool timeout")
    assert item["snippet"].startswith("[chat_extract] The pool timeout in src/cache.py")
    raw = {**hit, "source": "projection", "status": "historical", "authority": "raw_chat",
           "text": "the pool timeout was 30 seconds"}
    assert present([raw], "pool timeout")[0]["snippet"].startswith("[historical raw chat] ")


def _span(text: str) -> ResolvedSpan:
    return ResolvedSpan(SpanRef.from_text("c1", 0, 0, text, 0, len(text)), text, "p",
                        PrivacyLane.LOCAL_ONLY, (AuthorKind.HUMAN_TYPED,), ("text",),
                        complete_turn=True, context=text)


def _body(tier: str, statement: str) -> str:
    return (f"# [{tier} 2026-03] {statement}\n\n[Provenance: source_type={tier} | project=p | "
            f"evidence_date=2026-03-01 | harness=claude_code]\n\n{statement}\n")


def test_overclaimed_paraphrase_is_regraded_everywhere_it_shows() -> None:
    typed = "The staging timeout in src/cache.py defaults to 75ms for tests."
    paraphrase = typed.replace("75ms", "75 milliseconds")
    title = f"[human_verified 2026-03] {paraphrase}"
    authority, new_title, new_body, regraded = grade(
        "ar_1", title, _body("human_verified", paraphrase), [_span(typed)])
    assert regraded and authority == "chat_extract"
    assert "human_verified" not in new_title + new_body
    assert shown_tiers(new_title, new_body) == ["chat_extract"] * 3  # title, H1, provenance
    # a verbatim typed statement keeps its verified label; an understated one stays modest
    assert grade("ar_2", f"[human_verified 2026-03] {typed}", _body("human_verified", typed),
                 [_span(typed)])[:1] == ("human_verified",)
    assert grade("ar_3", f"[chat_extract 2026-03] {typed}", _body("chat_extract", typed),
                 [_span(typed)]) == ("chat_extract", f"[chat_extract 2026-03] {typed}",
                                     _body("chat_extract", typed), False)
