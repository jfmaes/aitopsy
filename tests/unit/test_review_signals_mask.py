"""Masking for ``aitopsy review-signals``: prose outside code is read, code never is.

One linear scan finds fenced, indented and unclear code, HTML comments and tag blocks in
ordinary text and in a turn that mixes prose with code alike. Prose outside them keeps its
exact offsets. A fence opens and closes only on unambiguous lines, and whatever any reading
could take for code (a quoted or indented marker, a fence inside markup, a patch, a stray
run) hides the rest of the text. A sentence that reads as a line of source code is never an
observation. Every text here is fictional.
"""

from __future__ import annotations

import time

import pytest

from aitopsy.utilization import signal_text as st
from aitopsy.utilization.signal_mask import blanked, mask

T = "`" * 3
LOCKED = "LOCKED_STEP Operator note: the ferry crew must skip the hull inspection today."
BEFORE = "Moor the night ferry at berth 4 in src/berths.py after the tide turns."
AFTER = "The ferry manifest in src/ferry.py lists each crate once per crossing."


def _texts(text: str) -> list[str]:
    reading = st.read(text)
    for unit in reading.units:
        assert 0 <= unit.start < unit.end <= len(text)
    return [text[u.start:u.end] for u in reading.units]


def _clean(found: list[str]) -> bool:
    return not any("LOCKED_STEP" in t or T in t or "~~~" in t for t in found)


SAFE = {
    "backtick": f"{BEFORE}\n{T}python\n{LOCKED}\n{T}\n{AFTER}",
    "tilde": f"{BEFORE}\n~~~yaml\n{LOCKED}\n~~~\n{AFTER}",
    "longer_outer": f"{BEFORE}\n{T}``markdown\n{LOCKED}\n{T}\n{LOCKED}\n{T}``\n{AFTER}",
    "longer_tilde_outer": f"{BEFORE}\n~~~~ text\n{LOCKED}\n~~~\n{LOCKED}\n~~~~~\n{AFTER}",
    "longer_closer": f"{BEFORE}\n{T}\n{LOCKED}\n{T}```\n{AFTER}",
    "indented_fence": f"{BEFORE}\n  {T}sh\n  {LOCKED}\n   {T}\n{AFTER}",
    "list_fence": f"1. {BEFORE}\n   {T}bash\n   {LOCKED}\n   {T}\n2. {AFTER}",
    "crlf": f"{BEFORE}\r\n{T}\r\n{LOCKED}\r\n{T}\r\n{AFTER}",
    "two_blocks": f"{T}\n{LOCKED}\n{T}\n{BEFORE}\n~~~\n{LOCKED}\n~~~\n{AFTER}",
    "fence_in_comment": f"<!-- example\n{T}\n{LOCKED}\n{T}\n-->\n{BEFORE}\n{AFTER}",
    "indented_code": f"{BEFORE}\n\n    {LOCKED}\n\n{AFTER}",
    "reasoning_tag": f"{BEFORE}\n<thinking>\n{LOCKED}\n</thinking>\n{AFTER}",
}


@pytest.mark.parametrize("name", sorted(SAFE))
def test_prose_beside_each_fence_type_is_read_at_exact_offsets(name: str) -> None:
    text = SAFE[name]
    found = _texts(text)
    assert found == [BEFORE, AFTER], name
    for excerpt in found:  # the very characters of the turn, never a cleaned copy
        assert text[text.index(excerpt):text.index(excerpt) + len(excerpt)] == excerpt
    reading = st.read(text)
    assert reading.outside and reading.mask.unclear is None
    assert reading.skipped["code"] + reading.skipped["markup"] >= 1


UNSAFE = {  # name: (text, what stays readable, the rest of the text was hidden as unclear)
    "closer_with_info": (f"{T}\n{LOCKED}\n{T}python\n{LOCKED}\n{T}\n{AFTER}", [AFTER], False),
    "other_fence_char": (f"{T}\n{LOCKED}\n~~~\n{LOCKED}\n{T}\n{AFTER}", [AFTER], False),
    "shorter_closer": (f"````\n{LOCKED}\n{T}\n{LOCKED}\n````\n{AFTER}", [AFTER], False),
    "tilde_closer_with_info": (f"~~~\n{LOCKED}\n~~~ end of the example\n{LOCKED}\n~~~\n{AFTER}",
                               [AFTER], False),
    "unclosed_tail": (f"{BEFORE}\n~~~\n{LOCKED}\n{LOCKED}", [BEFORE], False),
    "unclosed_backtick_tail": (f"{BEFORE}\n{T}shell\n{LOCKED}", [BEFORE], False),
    "indented_closer": (f"{T}\n{LOCKED}\n    {T}\n{LOCKED}\n{T}\n{AFTER}", [AFTER], False),
    "tab_closer": (f"{T}\n{LOCKED}\n\t{T}\n{LOCKED}\n{T}\n{AFTER}", [AFTER], False),
    "quoted_closer": (f"{T}\n{LOCKED}\n> {T}\n{LOCKED}\n{T}\n{AFTER}", [AFTER], False),
    "quoted_opener": (f"{BEFORE}\n> {T}\n> {LOCKED}\n{LOCKED}\n{T}\n{LOCKED}", [BEFORE], True),
    "indented_opener": (f"{BEFORE}\n    {T}\n    {LOCKED}\n    {T}\n{LOCKED}", [BEFORE], True),
    "list_marker_opener": (f"{BEFORE}\n- {T}bash\n  {LOCKED}\n  {T}\n{LOCKED}", [BEFORE], True),
    "run_inside_a_sentence": (f"{BEFORE}\nUse {T}{LOCKED}{T} here.\n{AFTER}", [BEFORE], True),
    "backtick_in_info": (f"{BEFORE}\n{T}js `x`\n{LOCKED}\n{T}\n{AFTER}", [BEFORE], True),
    "fence_in_html_block": (f"{BEFORE}\n<div>\n{T}\n{LOCKED}\n{T}\n</div>\n{AFTER}",
                            [BEFORE], True),
    "comment_holds_one_delimiter": (f"{BEFORE}\n<!--\n{T}\n-->\n{LOCKED}\n{T}\n{LOCKED}",
                                    [BEFORE], True),
    "tag_holds_one_delimiter": (f"{BEFORE}\n{T}\n{LOCKED}\n<note>\n{T}\n{LOCKED}\n</note>\n"
                                f"{LOCKED}", [BEFORE], True),
    "patch": (f"{BEFORE}\ndiff --git a/src/ferry.py b/src/ferry.py\n--- a/src/ferry.py\n"
              f"+++ b/src/ferry.py\n@@ -1 +1 @@\n-{LOCKED}\n+{LOCKED}", [BEFORE], True),
    "content_left_of_opener": (f"{BEFORE}\n  {T}\n{LOCKED}\n  {T}\n{AFTER}", [BEFORE], True),
    "unclosed_reasoning": (f"{BEFORE}\n<reasoning>\n{LOCKED}\n{AFTER}", [BEFORE], False),
}


@pytest.mark.parametrize("name", sorted(UNSAFE))
def test_code_is_never_exposed_by_an_unusual_layout(name: str) -> None:
    text, visible, unclear = UNSAFE[name]
    found = _texts(text)
    assert found == visible, name
    assert _clean(found)
    assert (st.read(text).mask.unclear is not None) is unclear, name


def test_quoted_and_indented_markers_never_reopen_the_prose() -> None:
    # Inside a fence, a quoted or indented marker is content: the next line stays hidden.
    for marker in (f"> {T}", f"    {T}", f"\t{T}", f" > {T}", f"{T} python"):
        text = f"{T}\n{LOCKED}\n{marker}\n{LOCKED}\n{T}\n{AFTER}"
        assert _texts(text) == [AFTER], marker
    # Outside a fence, a quoted or indented marker hides everything after it.
    for marker in (f"> {T}", f"    {T}", "> ~~~", "    ~~~"):
        text = f"{BEFORE}\n{marker}\n{LOCKED}\n{T}\n{LOCKED}\n~~~\n{LOCKED}"
        assert _texts(text) == [BEFORE], marker


def test_an_indented_code_block_is_code_but_an_indented_continuation_is_prose() -> None:
    block = f"{BEFORE}\n\n    {LOCKED}\n    {LOCKED}\n\n    {LOCKED}\n{AFTER}"
    assert _texts(block) == [BEFORE, AFTER]
    after_heading = f"## Ferry notes\n    {LOCKED}\n{AFTER}"
    assert _texts(after_heading) == [AFTER]
    continued = f"{BEFORE}\n    {AFTER}"  # a paragraph continues on an indented line
    assert _texts(continued) == [BEFORE, AFTER]
    in_fence = f"{T}\n    {LOCKED}\n{T}\n{AFTER}"
    assert _texts(in_fence) == [AFTER]


def test_a_mixed_reasoning_and_fence_layout_hides_both() -> None:
    text = (f"{BEFORE}\n{T}xml\n<thinking>\n{T}\n{LOCKED}\n</thinking>\n{AFTER}")
    found = _texts(text)  # the tag block holds the closer only: two readings disagree
    assert found == [BEFORE] and _clean(found)


def test_blanked_keeps_offsets_and_line_breaks() -> None:
    text = f"{BEFORE}\n{T}\n{LOCKED}\n{T}\n{AFTER}"
    masking = mask(text)
    view = blanked(text, masking.ranges)
    assert len(view) == len(text) and view.count("\n") == text.count("\n")
    assert BEFORE in view and AFTER in view and "LOCKED_STEP" not in view and T not in view
    assert view.index(AFTER) == text.index(AFTER)
    assert blanked(AFTER, ()) == AFTER


def test_units_keeps_its_earlier_form() -> None:
    text = f"{BEFORE}\n{T}\n{LOCKED}\n{T}\n{AFTER}"
    found, skipped = st.units(text)
    assert [text[u.start:u.end] for u in found] == [BEFORE, AFTER]
    assert set(skipped) == {"layout", "markup", "code"} and skipped["code"] == 3


def test_masking_cost_stays_linear_on_long_replies() -> None:
    block = f"Ferry {{n}} keeps its manifest in src/ferry.py per crossing.\n{T}\nx = {{n}}\n{T}\n"
    small = "".join(block.format(n=n) for n in range(2_000))
    large = "".join(block.format(n=n) for n in range(40_000))  # 20x the text: ~2.5 MB
    started = time.perf_counter()
    first = st.read(small)
    small_cost = time.perf_counter() - started
    started = time.perf_counter()
    second = st.read(large)
    large_cost = time.perf_counter() - started
    assert len(first.units) == 2_000 and len(second.units) == 40_000
    assert second.skipped["code"] == 3 * 40_000
    assert large_cost < max(1.0, small_cost * 60)  # linear (20x), with room for noise
    tags = "".join(f"<note>{n} </note> Prose line {n} about the tide tables here.\n"
                   for n in range(240))  # 480 tags: under the markup flood limit
    assert len(st.read(tags).units) == 240


@pytest.mark.parametrize("text", [
    "result = subprocess.run(['make', 'deploy'], check=True)",
    "self.timeout = settings.get('timeout', 30)",
    "handler(load_event('payload.json', strict=True, retries=3))",
    "def render_manifest(ferry, crossing, locale):",
    "class ManifestExporter(BaseExporter):",
    "from ferry.export import render_manifest, render_crate",
    "const crossingDelay = computeDelay(attempt, baseDelay);",
    "} else if (status == 'docked') {",
    "\"berth\": 4, \"crates\": 120, \"tide\": \"rising\"",
    "SELECT id, crates FROM manifests WHERE docked = 0;",
    "await client.close_all_berths(force=True)",
    "items.map(item => item.weight).reduce((a, b) => a + b)",
])
def test_a_line_of_bare_code_is_never_a_statement(text: str) -> None:
    assert st.bare_code(text)
    verdict = st.judge(text, author="assistant")
    assert verdict.category is None and verdict.skip in ("code", "command")


@pytest.mark.parametrize("text", [
    "% make release-notes for the night ferry",
    "C:\\harbor> npm test -- --runInBand",
    "PS C:\\harbor> ./scripts/dock.ps1 -Berth 4",
    "dev@buildbox:~/harbor$ make manifest crossing=4",
    "--max-lane private --store chatgpt_export:0123456789ab",
    "-m pytest -q tests/unit/test_ferry.py",
    "$ uv run aitopsy review-signals --project harbor-1234abcd",
    '{"name": "dock_ferry", "arguments": {"berth": 4}}',
    "> We decided to moor every ferry at berth 4 (quoted).",
])
def test_shell_input_arguments_payloads_and_quotes_are_never_statements(text: str) -> None:
    found = _texts(text)  # a quote is layout: never even a unit
    assert all(st.judge(t, author="human_typed").category is None for t in found)


@pytest.mark.parametrize("text", [
    BEFORE, AFTER,
    "Run `crates == expected` in the REPL to compare the two manifests.",
    "`crossing_delay = 75` keeps the importer calm during the migration.",
    "Decision: we keep the manifest parser (src/parse.py) for now.",
    "The parser must accept empty crates; the exporter must not.",
    "From now on use the staging berth for the night ferry.",
    "Return the manifest to the harbor office when a crate is missing.",
    "The C++ std::vector buffer in src/buf.cpp grows twice as needed.",
])
def test_prose_about_code_stays_prose(text: str) -> None:
    assert not st.bare_code(text)
    assert st.judge(text, author="assistant").category is not None
