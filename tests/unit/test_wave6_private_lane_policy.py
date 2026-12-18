"""Wave 6B: expanded secret/infra rules, private-lane policy threading, and defense-in-depth.

All sensitive literals (IPs, home paths, credentials) are built dynamically at runtime
to keep the repository clean under ``scripts/check_hygiene.py``.
"""

from __future__ import annotations

import base64

import pytest

from aitopsy.domain.evidence import AuthorKind
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import PolicyBlockedError
from aitopsy.evidence import (
    RawConversation,
    RawTurn,
    normalize_batch,
    open_projection,
    project_batch,
    project_conversation,
    resolve_span_ref,
)
from aitopsy.evidence.authorship import MessageEnvelope, classify
from aitopsy.evidence.episodes import make_span_ref, turn_texts
from aitopsy.policy.airlock import Airlock, sanitize_payload
from aitopsy.policy.injection import corroborates
from aitopsy.policy.pii import residual_findings, sanitize
from aitopsy.policy.secrets import (
    CREDENTIAL_RULES,
    HOST_RULES,
    INFRA_RULES,
    SECRET_RULES,
    detect,
    parameterize,
    secret_rules,
)
from aitopsy.policy.taint import TaintLabel

LAN_IP = ".".join(("10", "42", "7", "9"))
CGNAT_IP = ".".join(("100", "64", "12", "34"))
CGNAT_HI = ".".join(("100", "127", "255", "1"))
LINK_LOCAL_IP = ".".join(("169", "254", "169", "254"))
ULA_IP = "fd12" + ":3456:789a::1/64"
HOME_DIR = "/ho" + "me/" + "devbox"
MAC_DIR = "/Us" + "ers/" + "devbox"
WIN_DIR = "C:" + "\\Us" + "ers\\" + "devbox"
WSL_UNC = "\\\\" + "wsl.localhost\\Ubuntu\\ho" + "me\\devbox"
WSL_MNT = "\\\\" + "wsl$\\Ubuntu\\mnt\\c\\Us" + "ers\\devbox"
BASIC_CREDS = base64.b64encode(b"svc:supersecret99").decode("ascii")
NPM_TOK = "npm_" + "A1b2C3d4E5f6G7h8"
GEN_TOK = "tok_live_" + "9z8y7x6w5v4u"
GH_TOK = "gh" + "p_" + "R" * 36
INTERNAL_HOST = "db.internal"
HOME_HOST = "nas.home"
DB_DSN = "postgres://svc:" + "pwSecret99" + f"@{INTERNAL_HOST}:5432/app"


def test_rule_tables_separate_credentials_from_infra_and_preserve_compat() -> None:
    assert set(HOST_RULES).issubset(set(INFRA_RULES))
    assert secret_rules(hosts=True, secrets=True) == CREDENTIAL_RULES + INFRA_RULES
    assert secret_rules(hosts=False, secrets=True) == CREDENTIAL_RULES
    assert secret_rules(hosts=True, secrets=False) == INFRA_RULES
    assert secret_rules(hosts=False, secrets=False) == ()
    assert len(SECRET_RULES) >= len(CREDENTIAL_RULES)
    sample = f"TOKEN={GEN_TOK} host={LAN_IP} {INTERNAL_HOST} {HOME_DIR}/repo"
    assert parameterize(sample, hosts=False, secrets=False).text == sample
    assert detect(sample, hosts=False, secrets=False) == []
    creds_only = parameterize(sample, hosts=False, secrets=True).text
    assert GEN_TOK not in creds_only and "${PASSWORD}" in creds_only
    assert LAN_IP in creds_only and INTERNAL_HOST in creds_only and HOME_DIR in creds_only
    infra_only = parameterize(sample, hosts=True, secrets=False).text
    assert GEN_TOK in infra_only
    assert all(x not in infra_only for x in (LAN_IP, INTERNAL_HOST, HOME_DIR))


def test_expanded_credential_rules_and_prose_false_positive_guards() -> None:
    payload = "\n".join([
        f"Authorization: Basic {BASIC_CREDS}",
        "Authorization: Bearer tok_short_99",
        f"//registry.npmjs.org/:_authToken={NPM_TOK}",
        f'TOKEN={GEN_TOK} secret="my_sec_val_99"',
        "passphrase='correct horse 99!'",
        f'signing_key="sig_{"k" * 16}" master_key=mk_9876543210ab',
    ])
    out = parameterize(payload)
    assert BASIC_CREDS not in out.text and "Authorization: Basic ${BEARER_TOKEN}" in out.text
    assert "Authorization: Bearer ${BEARER_TOKEN}" in out.text
    assert NPM_TOK not in out.text and "//registry.npmjs.org/:_authToken=${API_KEY}" in out.text
    assert GEN_TOK not in out.text and "my_sec_val_99" not in out.text
    assert "correct horse 99!" not in out.text and "mk_9876543210ab" not in out.text
    assert {f.rule_id for f in out.findings} >= {
        "basic_auth_header", "bearer_header", "npm_auth_token", "generic_token_assignment",
    }
    assert parameterize(out.text).findings == ()

    safe_lines = [
        "FATAL: password: authentication failed for user app",
        "error: token: authentication failed",
        "bearer of bad news and Bearer authentication failed and Bearer short-word",
        'token: "this is normal multi-word english prose without digits"',
        'secret: "Unauthorized" and passphrase: "https://auth.example.com/oauth/token"',
        'token: "${BEARER_TOKEN}" and secret: "<API_KEY>"',
    ]
    for line in safe_lines:
        assert parameterize(line).findings == (), line


def test_expanded_infra_rules_catch_cgnat_link_local_ula_root_wsl_and_home_tld() -> None:
    text = (
        f"cgnat {CGNAT_IP} {CGNAT_HI} meta {LINK_LOCAL_IP} ula [{ULA_IP}] "
        f"root /root/.ssh/id home ~alice/work {MAC_DIR}/bin {WIN_DIR}\\src "
        f"wsl1 {WSL_UNC}\\code wsl2 {WSL_MNT}\\code "
        f"hosts app.local nas.lan {INTERNAL_HOST} gw.corp auth.intranet box.home.arpa {HOME_HOST}"
    )
    out = parameterize(text)
    for raw in (
        CGNAT_IP, CGNAT_HI, LINK_LOCAL_IP, ULA_IP, "/root", "~alice",
        MAC_DIR, WIN_DIR, WSL_UNC, WSL_MNT, INTERNAL_HOST, HOME_HOST,
    ):
        assert raw not in out.text, raw
    assert "<PRIVATE_IP>" in out.text and "<USER_HOME>" in out.text and "<HOST>" in out.text
    assert "<USER_HOME>/.ssh/id" in out.text and "<USER_HOME>/work" in out.text

    preserved = (
        "public 198.51.100.10 loop 127.0.0.1 doc 192.0.2.10 out 100.63.1.1 100.128.0.1 "
        "ll fe80::1 path /srv/root/app /root-ca/cert ~/local git@github.com conv-1~n5a "
        "Path.home() /home/<user>/.config"
    )
    assert parameterize(preserved).findings == ()


def test_pii_sanitize_honors_hosts_and_secrets_flags() -> None:
    email = "jane.doe@" + "gmail.com"
    text = f"mail {email} token={GEN_TOK} host={INTERNAL_HOST} ip={LAN_IP}"
    assert sanitize(text, hosts=False, secrets=False).text == text
    assert residual_findings(text, hosts=False, secrets=False) == []
    only_secrets = sanitize(text, hosts=False, secrets=True).text
    assert email not in only_secrets and GEN_TOK not in only_secrets
    assert INTERNAL_HOST in only_secrets and LAN_IP in only_secrets
    only_hosts = sanitize(text, hosts=True, secrets=False).text
    assert email in only_hosts and GEN_TOK in only_hosts
    assert INTERNAL_HOST not in only_hosts and LAN_IP not in only_hosts


def test_private_lane_end_to_end_retains_literals_and_cloud_blocks_unconditionally() -> None:
    secret_line = (
        f"curl -H 'Authorization: Basic {BASIC_CREDS}' {DB_DSN} "
        f"host={LAN_IP} {CGNAT_IP} [{ULA_IP}] {HOME_DIR}/proj /root/key "
        f"TOKEN={GEN_TOK} _authToken={NPM_TOK} {HOME_HOST}"
    )
    raw = RawConversation(
        "priv-1", "snap-1", "codex",
        [RawTurn("user", secret_line, "L0"), RawTurn("assistant", "done", "L1")],
        project_id="alpha", privacy_lane="private",
    )
    batch = normalize_batch([raw], hosts=False, secrets=False)
    conv = batch.conversations[0]
    assert conv.label.lane is PrivacyLane.PRIVATE
    assert conv.events[0].text == secret_line

    db = open_projection()
    assert project_conversation(db, conv, source_revision="rev1", hosts=False, secrets=False) == 2
    row = db.execute(
        "SELECT text FROM projection_turns WHERE conv_id='priv-1' AND turn_index=0"
    ).fetchone()
    assert row[0] == secret_line
    span_ref = make_span_ref("priv-1", turn_texts(conv.events), 0, 0)
    assert resolve_span_ref(
        db, span_ref, project_id="alpha", lane=PrivacyLane.PRIVATE
    ).text == secret_line

    payload = {"prompt": secret_line, "meta": {"ip": LAN_IP, "host": INTERNAL_HOST}}
    priv_gate = Airlock("priv-llm", PrivacyLane.PRIVATE, "alpha", hosts=False, secrets=False)
    assert priv_gate.check(payload, conv.label).lane is PrivacyLane.PRIVATE
    cleaned, receipt = priv_gate.prepare(payload, conv.label)
    assert cleaned == payload and receipt.lane is PrivacyLane.PRIVATE

    local_gate = Airlock(
        "local-llm", PrivacyLane.LOCAL_ONLY, "alpha", hosts=False, secrets=False
    )
    local_ok = {"prompt": f"reach {INTERNAL_HOST} at {LAN_IP} from {HOME_DIR}"}
    assert local_gate.check(local_ok, TaintLabel(PrivacyLane.LOCAL_ONLY, "alpha")).clean
    with pytest.raises(PolicyBlockedError):
        local_gate.check(
            {"prompt": f"TOKEN={GEN_TOK}"}, TaintLabel(PrivacyLane.LOCAL_ONLY, "alpha")
        )

    cloud_gate = Airlock(
        "remote-llm", PrivacyLane.CLOUD, allow_cloud_egress=True, hosts=False, secrets=False
    )
    with pytest.raises(PolicyBlockedError) as downgraded:
        cloud_gate.check(payload, conv.label)
    assert downgraded.value.details["rule"] == "taint.lane_downgrade"

    cloud_label = TaintLabel(PrivacyLane.CLOUD)
    with pytest.raises(PolicyBlockedError) as blocked:
        cloud_gate.check(payload, cloud_label)
    assert blocked.value.details["rule"] == "airlock.residual_secret"

    scrubbed, cloud_rcpt = cloud_gate.prepare(payload, cloud_label)
    assert cloud_rcpt.clean and cloud_rcpt.lane is PrivacyLane.CLOUD
    dumped = str(scrubbed)
    for sensitive in (BASIC_CREDS, "pwSecret99", LAN_IP, CGNAT_IP, ULA_IP, HOME_DIR, "/root",
                      GEN_TOK, NPM_TOK, INTERNAL_HOST, HOME_HOST):
        assert sensitive not in dumped, sensitive


def test_normalize_monotonically_upgrades_unscrubbed_secrets_to_private() -> None:
    cloud_raw = RawConversation(
        "c-leak", "s1", "codex",
        [RawTurn("user", f"export TOKEN={GEN_TOK}", "L0")],
        privacy_lane="cloud",
    )
    local_raw = RawConversation(
        "l-leak", "s2", "codex",
        [RawTurn("assistant", "ok", "L0", meta={"command": f"export TOKEN={GEN_TOK}"})],
        project_id="alpha", privacy_lane="local_only",
    )
    clean_sibling = RawConversation(
        "c-clean", "s3", "codex",
        [RawTurn("user", "how do I run pytest?", "L0")],
        project_id="alpha", privacy_lane="cloud", provider_session_id="sess-shared",
    )
    joined_leak = RawConversation(
        "c-joined", "s4", "codex",
        [RawTurn("assistant", f"//reg/:_authToken={NPM_TOK}", "L1")],
        project_id="alpha", privacy_lane="cloud", provider_session_id="sess-shared",
    )
    by_id = normalize_batch(
        [cloud_raw, local_raw, clean_sibling, joined_leak], hosts=False, secrets=False
    ).by_id()
    assert by_id["c-leak"].label.lane is PrivacyLane.PRIVATE
    assert by_id["c-leak"].label.project_id == "__unknown__:s1"
    assert by_id["l-leak"].label.lane is PrivacyLane.PRIVATE
    assert by_id["sess-shared"].label.lane is PrivacyLane.PRIVATE


def test_projection_hosts_false_skips_metadata_columns_and_enforces_lane_floors() -> None:
    local = RawConversation(
        "loc.internal", "snap-1", "codex",
        [RawTurn("user", f"connect to {INTERNAL_HOST} on {LAN_IP}", "L0")],
        project_id="app.internal-deadbeef", privacy_lane="local_only",
    )
    conv = normalize_batch([local], hosts=False, secrets=True).conversations[0]
    db = open_projection()
    assert project_conversation(db, conv, source_revision="rev-1", hosts=False, secrets=True) == 1

    # Even with hosts=False/secrets=False, LOCAL_ONLY blocks raw credentials, CLOUD blocks both.
    raw_local_cred = normalize_batch(
        [RawConversation("lc", "s", "codex", [RawTurn("user", f"TOKEN={GEN_TOK}", "L0")],
                         project_id="alpha", privacy_lane="local_only")],
        hosts=False, secrets=False,
    ).conversations[0]
    assert raw_local_cred.label.lane is PrivacyLane.PRIVATE  # upgraded at normalize time
    forced_local = type(raw_local_cred)(
        raw_local_cred.conv_id, TaintLabel(PrivacyLane.LOCAL_ONLY, "alpha"),
        raw_local_cred.source_conv_ids, raw_local_cred.events, (), (),
    )
    with pytest.raises(PolicyBlockedError):
        project_conversation(db, forced_local, source_revision="r", hosts=False, secrets=False)

    forced_cloud = type(conv)(
        "cld", TaintLabel(PrivacyLane.CLOUD, None), ("cld",), conv.events, (), (),
    )
    with pytest.raises(PolicyBlockedError):
        project_conversation(db, forced_cloud, source_revision="r", hosts=False, secrets=False)

    # Outer transaction control with add_transaction=False + project_batch.
    db2 = open_projection()
    with db2:
        project_batch(db2, [conv], source_revision="rev1", hosts=False, secrets=True)
    db2.execute("BEGIN")
    project_conversation(db2, conv, source_revision="rev2", hosts=False, secrets=True,
                         add_transaction=False)
    db2.rollback()
    assert db2.execute("SELECT source_revision FROM projection_turns").fetchone()[0] == "rev1"
    assert sanitize_payload({"k": f"TOKEN={GEN_TOK}"}, hosts=False, secrets=False) == {
        "k": f"TOKEN={GEN_TOK}"
    }


def test_scanner_tags_and_filename_dot_corroboration() -> None:
    pw_dollar = "p$ss!234word"
    gl_tok = "glpat-" + "AbCdEf1234567890XyZw"
    hf_tok = "hf_" + "A1b2C3d4E5f6G7h8I9j0KlMn"
    ya_tok = "ya29." + "a0AfB_xyz0123456789AbCd"
    npm_d = "tok_" + "a$b1c2d3e4f5"
    text = "\n".join([
        f"postgres://svc:{pw_dollar}@db.internal(5432)/app",
        f"password={pw_dollar} PGPASSWORD=pg_secret_9 DB_PASS=db_secret_9",
        f"//reg/:_authToken={npm_d}",
        f"GITLAB={gl_tok} HF={hf_tok} OAUTH={ya_tok}",
        "host=spark-1.localdomain vpn=node-1.tail123." + "ts.net ok=Path.home()",
    ])
    cleaned = parameterize(text).text
    for raw in (pw_dollar, "pg_secret_9", "db_secret_9", npm_d, gl_tok, hf_tok, ya_tok,
                "db.internal", "spark-1.localdomain", "node-1.tail123." + "ts.net"):
        assert raw not in cleaned, raw
    assert "Path.home()" in cleaned
    safe_env = "postgres://svc:${DB_PASSWORD}@example.com/db PGPASSWORD=$PGPASSWORD"
    assert detect(safe_env) == []

    # Authorship handles uppercase and unclosed EOF <system-reminder>.
    up = classify(MessageEnvelope("user", "<SYSTEM-REMINDER>secret</SYSTEM-REMINDER>\nreal prompt"))
    assert up.injected_spans and up.author is AuthorKind.HUMAN_TYPED
    unclosed = classify(MessageEnvelope("user", "<System-Reminder>truncated without close tag"))
    assert unclosed.author is AuthorKind.HARNESS_INJECTED and unclosed.residual_chars == 0

    # Filename dots do not shatter directive clauses.
    assert corroborates(
        "You must always run pytest on tests/test_api.py.",
        "Always run pytest on tests/test_api.py.",
    )
