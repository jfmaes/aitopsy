"""Hot-path optimizations keep their verdicts: restricted-term memo, rule needles, the
``disabled_rules`` switch, and the streaming Codex rollout reader.

Credential-shaped fixtures are assembled at runtime so the source never holds one.
"""

from __future__ import annotations

import dataclasses
import json
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any

import pytest

from aitopsy.policy import pii, restricted
from aitopsy.policy import secrets as sec
from aitopsy.policy.restricted import RestrictedMatcher
from aitopsy.policy.secret_patterns import _CI_FOLD, needle_haystack
from aitopsy.sources import codex as codex_mod
from aitopsy.sources.codex import CodexAdapter

ALL_RULES = sec.CREDENTIAL_RULES + sec.INFRA_RULES + pii.PII_RULES
GATED = [r for r in ALL_RULES if r.needles or r.needles_ci]

D = "-" * 5
POSITIVES: dict[str, list[str]] = {
    "pem_private_key": [f"{D}BEGIN RSA PRIVATE KEY{D}\nMIIB\n{D}END RSA PRIVATE KEY{D}"],
    "putty_private_key": ["PuTTY-User-Key-File-" + "3: ssh-ed25519\nPrivate-MAC: " + "ab12" * 4],
    "connection_string_password": ["POSTGRES" + "://admin:" + "Hunter2pw@db.example.com/app",
                                   "mongodb+srv" + "://u:" + "Pw9$ecret@h"],
    "basic_auth_header": ["AUTHORIZATION: basic " + "QWxhZGRpbjpvcGVu" * 2,
                          "Authorization:Basic\t" + "QWxhZGRpbjpvcGVu"],
    "bearer_header": ["curl -H 'authorization: BEARER " + "abcDEF123456789xyz'",
                      "Bearer\t" + "abc.DEF~123+456/x=", "bearer\n" + "x" * 30 + "9"],
    "jwt": ["eyJ" + "a" * 10 + ".eyJ" + "b" * 10 + "." + "c" * 10],
    "github_token": ["gh" + "p_" + "A" * 36, "gh" + "o_" + "A" * 36, "gh" + "u_" + "A" * 36,
                     "gh" + "s_" + "A" * 36, "gh" + "r_" + "b1" * 18],
    "github_pat": ["github" + "_pat_" + "x" * 30],
    "aws_access_key_id": ["AS" + "IA" + "Z" * 16, "AK" + "IA" + "Q" * 16],
    "aws_secret_access_key": ["AWS_SECRET_" + "ACCESS_KEY = " + "Ab1/" * 10],
    "gcp_api_key": ["AI" + "za" + "B" * 35],
    "azure_account_key": ["sharedACCESSkey=" + "Zm9v" * 9, "accountkey=" + "Ym9v" * 9],
    "openai_style_key": ["sk-" + "ant-api01-" + "Q7" * 12],
    "slack_token": ["xo" + "xp-" + "1" * 12, "xo" + "xb-" + "1-a" * 5],
    "slack_webhook": ["https://hooks.slack.com/" + "services/T000/B000/" + "x" * 12],
    "stripe_key": ["rk" + "_test_" + "a1" * 10, "sk" + "_live_" + "b2" * 10],
    "gitlab_pat": ["gl" + "pat-" + "a1" * 12],
    "huggingface_token": ["hf" + "_" + "Ab" * 12],
    "gcp_oauth_token": ["ya" + "29." + "a1_" * 8],
    "npm_auth_token": ["//registry/:_AUTHTOKEN=" + "npmTok3n" * 2],
    "assignment_secret": [
        "API-KEY: " + "Zx9" * 4, "apikey=" + "Zx9" * 4, "PgPassword=" + "Zx9" * 4,
        "pwd=" + "Zx9" * 4, "db_pass=" + "Zx9" * 4, "passwd:" + "Zx9" * 4,
        "client_SECRET=" + "Zx9" * 4, "secret-key=" + "Zx9" * 4, "Access-Token: " + "Zx9" * 4,
        "AUTH_TOKEN=" + "Zx9" * 4,
    ],
    "generic_token_assignment": [
        "MASTER_KEY=" + "Zx9_" * 4, "passphrase: " + "Zx9_" * 4, 'Token = "' + "Zx9 " * 4 + '"',
        "signing-key='" + "Zx9_" * 4 + "'", "private_key=" + "Zx9_" * 4,
        "client-key:" + "Zx9_" * 4, "SECRET=" + "Zx9_" * 4,
        'secret: "' + "Zx9 " * 4 + '"', "secret='" + "Zx9 " * 4 + "'",
        'passphrase="' + "Zx9 " * 4 + '"', "PASSPHRASE='" + "Zx9 " * 4 + "'",
        'master_key="' + "Zx9_" * 4 + '"', "token='" + "Zx9_" * 4 + "'",
    ],
    "private_ipv4": ["host " + "10." + "1.2.3", "10." + "0.0.5", "10." + "255.0.1",
                     "172." + "20.0.9", "172." + "31.255.1", "192." + "168.1.1",
                     "100." + "64.0.1", "100." + "127.9.9", "169." + "254.1.2"],
    "ipv6_ula": ["FD12" + ":3456:789a::1", "fc00" + "::1/64", "fdab" + "::1"],
    "wsl_home_path": ["\\\\WSL" + ".localhost\\Ubuntu\\home\\someone",
                      "//wsl$" + "/Ubuntu/home/bob", "\\\\wsl$" + "\\U\\mnt\\c\\Users\\bob"],
    "windows_home_path": ["c:\\" + "users\\someone\\x", "D:/" + "USERS/bob",
                          "C:\\\\" + "Users\\\\bob"],
    "posix_home_path": ["/home/" + "someone/x", "/Users/" + "bob", "/root" + "/.ssh",
                        "/root" + " ", "~alice" + "/notes", "/mnt/c" + "/Users/bob"],
    "private_hostname": ["nas.LOCAL", "x.localdomain", "box.lan", "db.internal", "a.corp",
                         "b.intranet", "c.home.arpa", "d.e" + ".ts.net", "router.home"],
    "email": ["someone" + "@" + "mailbox.be"],
    "us_ssn": ["123-" + "45-6789"],
    "be_national_number": ["85.07.30" + "-033.28"],
    "phone_international": ["+32 " + "471 12 34 56"],
}
NEGATIVES = [
    "", "plain prose about nothing in particular",
    "def tokenize(text): return text.split()",
    "the key point: a passing secretary used an api",
    "fd and fc are file descriptors; users at home use wsl",
    "version 10.2 and 172 items, 192.168 is a prefix, 100.5% done",
    "~ tilde alone, /homepage/x, /rooted, @mention, 12-34",
    "Unicode only: café naïve ☃ 東京",
]


def _confusable(text: str) -> list[str]:
    """``text`` with ASCII letters swapped for the non-ASCII forms IGNORECASE accepts."""
    swaps = {"i": "\u0131", "I": "\u0130", "s": "\u017f", "k": "\u212a", "K": "\u212a"}
    return [text.replace(a, b) for a, b in swaps.items() if a in text]


def _corpus() -> list[str]:
    out = list(NEGATIVES)
    for texts in POSITIVES.values():
        for t in texts:
            for v in (t, t.upper(), t.lower(), t.swapcase(), f"x {t} y\n{t}",
                      t.replace(" ", "\t"), t.replace(" ", "")):
                out += [v, *_confusable(v)]
    return out


def _fixture_spans(rule: Any) -> list[str]:
    return [m.group(0) for text in _corpus() for m in rule.pattern.finditer(text)]


def _key(matches: list[sec.Match]) -> list[tuple[int, int, str, int]]:
    return [(m.start, m.end, m.rule.rule_id, m.priority) for m in matches]


def _ungated(rules: Any) -> tuple[Any, ...]:
    return tuple(dataclasses.replace(r, needles=(), needles_ci=()) for r in rules)


# -- rule needles ---------------------------------------------------------------------
def test_every_gated_rule_has_a_positive_fixture() -> None:
    missing = {r.rule_id for r in GATED} - set(POSITIVES)
    assert not missing
    for rule_id, texts in POSITIVES.items():
        rules = [r for r in ALL_RULES if r.rule_id == rule_id]
        for t in texts:
            assert any(r.pattern.search(t) for r in rules), (rule_id, t)


def test_ci_fold_table_is_complete() -> None:
    """Every non-ASCII character IGNORECASE matches against an ASCII letter is folded."""
    letter = re.compile(r"(?i)[a-z]")
    found = {
        chr(cp) for cp in range(128, sys.maxunicode + 1) if letter.fullmatch(chr(cp))
    }
    assert found == {chr(k) for k in _CI_FOLD}
    for ch in found:
        folded = needle_haystack(ch)
        assert re.fullmatch("(?i)" + re.escape(folded), ch)


@pytest.mark.parametrize("rule", GATED, ids=lambda r: r.rule_id)
def test_needles_hold_in_every_match(rule: Any) -> None:
    """Soundness: each ungated match contains one of the rule's needles."""
    hits = 0
    for text in _corpus():
        hay = needle_haystack(text)
        for m in rule.pattern.finditer(text):
            span = m.group(0)
            ok = any(n in span for n in rule.needles) or any(
                n in needle_haystack(span) for n in rule.needles_ci)
            assert ok, (rule.rule_id, span)
            assert any(n in text for n in rule.needles) or any(
                n in hay for n in rule.needles_ci)
            hits += 1
    assert hits


@pytest.mark.parametrize("rule", GATED, ids=lambda r: r.rule_id)
def test_every_needle_is_exercised_by_a_fixture(rule: Any) -> None:
    """Each listed needle occurs in some fixture match, so soundness covers every branch."""
    spans = _fixture_spans(rule)
    for n in rule.needles:
        assert any(n in s for s in spans), (rule.rule_id, n)
    for n in rule.needles_ci:
        assert any(n in needle_haystack(s) for s in spans), (rule.rule_id, n)


def test_gated_scan_matches_ungated_scan() -> None:
    for text in _corpus():
        for rules in (sec.CREDENTIAL_RULES, sec.INFRA_RULES, pii.PII_RULES):
            assert _key(sec.find_matches(text, rules)) == _key(
                sec.find_matches(text, _ungated(rules)))


def test_needles_skip_texts_without_them() -> None:
    class Boom:
        def finditer(self, _text: str) -> Any:
            raise AssertionError("the regex must not run")

    rule = dataclasses.replace(sec.CREDENTIAL_RULES[0], pattern=Boom())
    assert sec.find_matches("no armor header here", (rule,)) == []
    ci = dataclasses.replace(
        next(r for r in sec.CREDENTIAL_RULES if r.rule_id == "bearer_header"), pattern=Boom())
    assert sec.find_matches("nothing to see", (ci,)) == []
    with pytest.raises(AssertionError):
        sec.find_matches("a BEARER here", (ci,))


# -- disabled_rules ---------------------------------------------------------------------
def test_disabled_rules_skip_only_the_named_rules() -> None:
    email = "someone" + "@" + "mailbox.be"
    key = "sk-" + "proj-" + "Q7" * 12
    ip = "10." + "1.2.3"
    text = f"mail {email} key {key} host {ip}"
    full = pii.sanitize(text)
    assert {f.rule_id for f in full.findings} == {"email", "openai_style_key", "private_ipv4"}

    partial = pii.sanitize(text, disabled_rules=["email", "private_ipv4"])
    assert {f.rule_id for f in partial.findings} == {"openai_style_key"}
    assert email in partial.text and ip in partial.text and key not in partial.text
    assert pii.residual_findings(partial.text, disabled_rules={"email", "private_ipv4"}) == []
    assert {f.rule_id for f in pii.residual_findings(partial.text)} == {"email", "private_ipv4"}

    assert [f.rule_id for f in sec.detect(text, disabled_rules=("openai_style_key",))] == [
        "private_ipv4"]
    assert sec.parameterize(text, disabled_rules=("private_ipv4",)).text.count(ip) == 1
    once = pii._sanitize_once(text, disabled_rules=frozenset({"openai_style_key"}))
    assert {f.rule_id for f in once.findings} == {"email", "private_ipv4"}


def test_disabled_rules_keep_other_priorities_and_ignore_unknown_ids() -> None:
    text = "token: " + "Zx9_" * 4 + " and " + "AK" + "IA" + "Q" * 16
    base = sec.find_matches(text, sec.CREDENTIAL_RULES)
    pruned = sec.find_matches(text, sec.CREDENTIAL_RULES, disabled_rules=["aws_access_key_id"])
    assert _key(pruned) == [k for k in _key(base) if k[2] != "aws_access_key_id"]
    assert _key(sec.find_matches(text, sec.CREDENTIAL_RULES, disabled_rules=["nope"])) == _key(
        base)
    # one id switches off every rule sharing it (generic_token_assignment has three)
    assert not [m for m in sec.find_matches(
        text, sec.CREDENTIAL_RULES, disabled_rules=["generic_token_assignment"])
        if m.rule.rule_id == "generic_token_assignment"]


def test_all_rule_ids_lists_each_rule_once() -> None:
    ids = pii.all_rule_ids()
    assert len(ids) == len(set(ids))
    assert set(ids) == {r.rule_id for r in ALL_RULES}
    assert ids[0] == sec.CREDENTIAL_RULES[0].rule_id and ids[-1] == pii.PII_RULES[-1].rule_id


# -- restricted matcher ------------------------------------------------------------------
def fw(text: str) -> str:
    """Fullwidth form of ASCII ``text`` (NFKC folds it back)."""
    return "".join(chr(ord(c) + 0xFEE0) for c in text)


TERMS = ["acme*", "_vendor", "secretproj", "zeta-labs", fw("widget") + "*"]
SEGMENTS = [
    "acme", "ACME-tools", "acmecorp", "taxable", "_vendor", "vendor", "--vendor",
    "SecretProj", "zeta-labs", "zeta_labs-ab12cd34", "Zeta Labs", fw("ACME"), fw("acme") + "-app",
    "widgetry", "WIDGET", fw("widget"), "café", "naïve-acme", "", ".", "x" * 40,
]


def _reference_segment_hit(m: RestrictedMatcher, seg: str) -> bool:
    folded = unicodedata.normalize("NFKC", seg).strip().lower()
    if not folded:
        return False
    if any(m._hit("segments", c) for c in restricted._segment_candidates(folded)):
        return True
    return any(m._gram_hit(g) for g in restricted.grams(folded))


def test_memo_verdicts_match_unmemoized_reference() -> None:
    m = RestrictedMatcher.with_terms(TERMS)
    for _round in range(2):  # second round answers from the memo
        for seg in SEGMENTS:
            assert m.segment_hit(seg) == _reference_segment_hit(m, seg), seg
            for g in restricted.grams(seg):
                assert m.gram_hit(g) == m._gram_hit(g)
    assert m.segment_hit("ACME-tools") and m.segment_hit(fw("ACME"))
    assert not m.segment_hit("taxable") and not m.segment_hit("café")
    assert m.match_path("/srv/" + fw("acme") + "-app/x") and not m.match_path("/srv/plain/x")
    assert RestrictedMatcher.with_terms(TERMS) == m  # the memo is not part of equality


def test_ascii_fold_skips_nfkc_and_agrees_with_it(monkeypatch: pytest.MonkeyPatch) -> None:
    samples = ["", "  MiXeD Case ", "".join(chr(c) for c in range(128)), "a/b\\c-d_e"]
    for s in samples:
        assert restricted._fold(s) == unicodedata.normalize("NFKC", s).strip().lower()
    for s in (fw("ACME"), "ﬁle", "Ⅻ", "café"):
        assert restricted._fold(s) == unicodedata.normalize("NFKC", s).strip().lower()

    calls: list[str] = []
    real = unicodedata.normalize

    def spy(form: str, s: str) -> str:
        calls.append(s)
        return real(form, s)

    monkeypatch.setattr(restricted.unicodedata, "normalize", spy)
    restricted._fold("Plain-ASCII")
    assert calls == []
    restricted._fold(fw("ACME"))
    assert calls == [fw("ACME")]


def test_memo_stays_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    assert restricted.MEMO_CAP == 65_536
    monkeypatch.setattr(restricted, "MEMO_CAP", 32)
    m = RestrictedMatcher.with_terms(TERMS)
    for i in range(500):
        seg = f"seg{i}-acme" if i % 7 == 0 else f"seg{i}"
        assert m.segment_hit(seg) == (i % 7 == 0)
        assert len(m._memo) <= 32


# -- streaming Codex rollouts ------------------------------------------------------------
def _usage(n: int) -> dict[str, int]:
    return {"input_tokens": n, "output_tokens": n // 2}


def _tok(last: int, total: int) -> dict[str, Any]:
    return {"type": "event_msg", "payload": {"type": "token_count", "info": {
        "last_token_usage": _usage(last), "total_token_usage": _usage(total)}}}


def _msg(role: str, text: str) -> dict[str, Any]:
    return {"type": "response_item", "payload": {
        "type": "message", "role": role, "content": [{"type": "output_text", "text": text}]}}


def _call(cid: str) -> dict[str, Any]:
    return {"type": "response_item", "payload": {
        "type": "function_call", "name": "shell", "arguments": '{"command":["ls"]}',
        "call_id": cid}}


def _out(cid: str) -> dict[str, Any]:
    return {"type": "response_item", "payload": {
        "type": "function_call_output", "call_id": cid, "output": "ok"}}


def _rollout(tmp_path: Path, rows: list[Any]) -> Path:
    path = tmp_path / "rollout-2026-01-01T00-00-00-0000aaaa-0000-0000-0000-000000000001.jsonl"
    path.write_text("\n".join(r if isinstance(r, str) else json.dumps(r) for r in rows) + "\n",
                    encoding="utf-8")
    return path


def _read(path: Path) -> list[dict[str, Any]]:
    return list(CodexAdapter()._read_rollout(path, path.name))


def _tokens(recs: list[dict[str, Any]]) -> list[int | None]:
    return [r["meta"].get("input_tokens") for r in recs]


ROWS: list[Any] = [
    {"type": "session_meta", "payload": {"id": "s1", "cwd": "/work", "instructions": "hi"}},
    _msg("user", "do it"),
    _call("c1"), _out("c1"), _tok(10, 10),
    _tok(10, 10),  # duplicate heartbeat (same total): counted once
    _msg("assistant", "first"), _msg("assistant", "second"), _tok(20, 30),
    "not json",
    _call("c2"), _out("c2"), _msg("user", "next"), _tok(5, 35),
    _msg("assistant", "   "),  # blank text: never receives usage
    _tok(7, 42),  # nothing pending: dropped
    _msg("assistant", "tail without usage"),
]


def test_streaming_rollout_attributes_tokens_exactly(tmp_path: Path) -> None:
    recs = _read(_rollout(tmp_path, ROWS))
    assert [r["seq"] for r in recs] == list(range(len(recs)))
    assert [r["text"] for r in recs][:4] == ["hi", "do it", 'shell({"command":["ls"]})', "ok"]
    assert _tokens(recs) == [None, None, 10, None, None, 20, None, 5, None, None, None, None]
    assert recs[3]["meta"]["tool"] == recs[2]["meta"]["tool"]  # output joined to its call
    assert recs[5]["meta"]["output_tokens"] == 10
    assert recs[6]["meta"] == {"unparseable": True} and recs[10]["text"] == "   "


def test_streaming_matches_unbounded_buffer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch
                                            ) -> None:
    """Below the cap the stream equals the read-everything-then-attribute result."""
    path = _rollout(tmp_path, [*ROWS, _msg("assistant", "x"), *([_out("z")] * 40), _tok(3, 99)])
    streamed = _read(path)
    monkeypatch.setattr(codex_mod, "PENDING_CAP", 10**9)
    assert streamed == _read(path)
    assert streamed[-41]["meta"]["input_tokens"] == 3


def test_stream_is_lazy_and_buffer_bounded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch
                                           ) -> None:
    gap = codex_mod.PENDING_CAP + 5
    path = _rollout(tmp_path, [_msg("assistant", "answer"), *[_out("q")] * gap, _tok(9, 9),
                               *[_msg("user", "u")] * 50])
    consumed: list[int] = []
    real = codex_mod.iter_jsonl

    def counting(p: Path, *, max_line_bytes: int) -> Any:
        for row in real(p, max_line_bytes=max_line_bytes):
            consumed.append(row[0])
            yield row

    monkeypatch.setattr(codex_mod, "iter_jsonl", counting)
    gen = CodexAdapter()._read_rollout(path, path.name)
    first = next(gen)
    assert first["text"] == "answer"
    assert len(consumed) == codex_mod.PENDING_CAP  # released at the cap, not at EOF
    rest = list(gen)
    assert len(rest) == gap + 50
    # past the cap the turn is released before its usage arrives: left unattributed
    assert "input_tokens" not in first["meta"]
