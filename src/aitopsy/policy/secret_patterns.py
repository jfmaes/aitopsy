"""Compiled credential, PII-adjacent, and infrastructure/host literal rule tables.

Split out of :mod:`aitopsy.policy.secrets` so both modules stay concise.
``CREDENTIAL_RULES`` matches secrets/tokens/passwords; ``INFRA_RULES`` matches
private/CGNAT/link-local IPs, IPv6 ULA addresses, user home paths (POSIX,
Windows, WSL UNC), and private hostnames.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from aitopsy.domain.policy import SecretKind

API_KEY = "${API_KEY}"
BEARER_TOKEN = "${BEARER_TOKEN}"
DB_PASSWORD = "${DB_PASSWORD}"
PRIVATE_KEY = "${PRIVATE_KEY}"
PASSWORD = "${PASSWORD}"
PRIVATE_IP = "<PRIVATE_IP>"
USER_HOME = "<USER_HOME>"
PRIVATE_HOST = "<HOST>"

_OCTET = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
_GEN_KEY = (
    r"(?i)(?<![A-Za-z0-9])(?:token|secret|passphrase|private[_-]?key|"
    r"signing[_-]?key|client[_-]?key|master[_-]?key)\b[\"']?\s*[:=]"
)
_GEN_KEY_NEEDLES = ("token", "secret", "passphrase", "key")
_PLACEHOLDER_RE = re.compile(r"\$\{[^}]+\}|<[^>\r\n]+>")
_ENV_VAR_RE = re.compile(r"\$[A-Z_][A-Z0-9_]*")
_URL_PREFIX_RE = re.compile(r"(?i)^[a-z][a-z0-9+.\-]*://")
_CRED_SYMBOLS = frozenset("_+/=$@#%^&*~|\\[]{}<>!")


@dataclass(frozen=True, slots=True)
class Rule:
    """One detector. ``rule_id`` is the name ``[privacy].disabled_rules`` refers to.

    ``needles`` / ``needles_ci`` are an optional literal pre-gate: the regex only runs on a
    text holding at least one of them (``needles`` case-sensitively, ``needles_ci``
    case-insensitively, lower-case). Only list a literal that *every* match of ``pattern``
    must contain -- a needle that a match can avoid silently disables detection.
    """

    rule_id: str
    kind: Any  # SecretKind, or a PII kind enum from aitopsy.policy.pii
    pattern: re.Pattern[str]
    placeholder: str
    group: int = 0
    validator: Any = None  # optional callable(str) -> bool for checksum/prose rules
    needles: tuple[str, ...] = ()
    needles_ci: tuple[str, ...] = ()


def _r(pattern: str, flags: int = 0) -> re.Pattern[str]:
    return re.compile(pattern, flags)


# The only non-ASCII characters ``re.IGNORECASE`` matches against an ASCII letter
# (U+0130, U+0131, U+017F, U+212A); mapping them first keeps ``needles_ci`` exact.
_CI_FOLD = str.maketrans({"\u0130": "i", "\u0131": "i", "\u017f": "s", "\u212a": "k"})


def needle_haystack(text: str) -> str:
    """``text`` folded so a lower-case ``needles_ci`` literal is found wherever
    ``re.IGNORECASE`` could match it."""
    return text.lower() if text.isascii() else text.translate(_CI_FOLD).lower()


def _secretish(value: str) -> bool:
    """Assignment values must look like credentials, not prose (keeps error text)."""
    if _ENV_VAR_RE.fullmatch(value):
        return False
    classes = sum(
        (
            any(c.islower() for c in value),
            any(c.isupper() for c in value),
            any(c.isdigit() for c in value),
            any(not c.isalnum() for c in value),
        )
    )
    return classes >= 2 or len(value) >= 24


def _bearerish(value: str) -> bool:
    """Reject natural English words after ``Bearer`` while catching shorter tokens."""
    if len(value) >= 16:
        return not (value.isalpha() and len(value) < 24)
    return any(c.isdigit() for c in value) or any(c in "._~+/=" for c in value)


def _token_secretish(value: str) -> bool:
    """Validator for ``generic_token_assignment``: keep prose, URLs, placeholders."""
    text = value.strip()
    if len(text) < 12 or _URL_PREFIX_RE.match(text) or _ENV_VAR_RE.fullmatch(text):
        return False
    stripped = _PLACEHOLDER_RE.sub("", text).strip()
    if not stripped or (stripped != text and len(stripped) < 12):
        return False
    if any(c.isspace() for c in text) and not any(
        c.isdigit() or c in _CRED_SYMBOLS for c in text
    ):
        return False
    if text.isalpha() and text[0].isupper() and text[1:].islower() and len(text) < 24:
        return False
    compact = "".join(c for c in text if not c.isspace())
    return _secretish(compact)


# Ordered by priority: earlier rules win overlapping spans.
CREDENTIAL_RULES: tuple[Rule, ...] = (
    Rule(
        "pem_private_key",
        SecretKind.PRIVATE_KEY,
        _r(
            r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----"
            r"[\s\S]*?-----END (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----"
        ),
        PRIVATE_KEY,
        needles=("-----BEGIN ",),
    ),
    Rule(
        "putty_private_key",
        SecretKind.PRIVATE_KEY,
        _r(r"PuTTY-User-Key-File-\d+:[\s\S]*?Private-MAC: [0-9a-f]+"),
        PRIVATE_KEY,
        needles=("PuTTY-User-Key-File-",),
    ),
    Rule(
        "connection_string_password",
        SecretKind.CONNECTION_STRING,
        _r(
            r"(?i)\b[a-z][a-z0-9+.\-]{1,20}://[^\s:/@'\"]+:"
            r"(?!\$[A-Z_][A-Z0-9_]*@)((?:\$(?!\{)|[^\s@/'\"$<>{}])+)@"
        ),
        DB_PASSWORD,
        group=1,
        needles=("://",),
    ),
    Rule(
        "basic_auth_header",
        SecretKind.TOKEN,
        _r(r"(?i)\bAuthorization:\s*Basic\s+([A-Za-z0-9+/]{12,}=*)"),
        BEARER_TOKEN,
        group=1,
        needles_ci=("authorization:",),
    ),
    Rule(
        "bearer_header",
        SecretKind.TOKEN,
        _r(r"(?i)\bBearer\s+([A-Za-z0-9._~+/\-]{10,}=*)"),
        BEARER_TOKEN,
        group=1,
        validator=_bearerish,
        needles_ci=("bearer",),
    ),
    Rule(
        "jwt",
        SecretKind.TOKEN,
        _r(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"),
        BEARER_TOKEN,
        needles=(".eyJ",),
    ),
    Rule(
        "github_token",
        SecretKind.TOKEN,
        _r(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36,}\b"),
        API_KEY,
        needles=("ghp_", "gho_", "ghu_", "ghs_", "ghr_"),
    ),
    Rule(
        "github_pat",
        SecretKind.TOKEN,
        _r(r"\bgithub_pat_[A-Za-z0-9_]{22,}\b"),
        API_KEY,
        needles=("github_pat_",),
    ),
    Rule(
        "aws_access_key_id",
        SecretKind.API_KEY,
        _r(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
        API_KEY,
        needles=("AKIA", "ASIA"),
    ),
    Rule(
        "aws_secret_access_key",
        SecretKind.API_KEY,
        _r(r"(?i)aws_secret_access_key\s*[=:]\s*[\"']?([A-Za-z0-9/+=]{40})(?![A-Za-z0-9/+=])"),
        API_KEY,
        group=1,
        needles_ci=("aws_secret_access_key",),
    ),
    Rule(
        "gcp_api_key",
        SecretKind.API_KEY,
        _r(r"\bAIza[0-9A-Za-z_\-]{35}(?![0-9A-Za-z_\-])"),
        API_KEY,
        needles=("AIza",),
    ),
    Rule(
        "azure_account_key",
        SecretKind.API_KEY,
        _r(r"(?i)\b(?:AccountKey|SharedAccessKey)=([A-Za-z0-9+/=]{30,})"),
        API_KEY,
        group=1,
        needles_ci=("accountkey=", "sharedaccesskey="),
    ),
    Rule(
        "openai_style_key",
        SecretKind.API_KEY,
        _r(r"\bsk-(?:proj-|ant-(?:api\d\d-)?|svcacct-)?[A-Za-z0-9_\-]{20,}"),
        API_KEY,
        needles=("sk-",),
    ),
    Rule(
        "slack_token",
        SecretKind.TOKEN,
        _r(r"\bxox[abposr]-[A-Za-z0-9-]{10,}"),
        API_KEY,
        needles=("xox",),
    ),
    Rule(
        "slack_webhook",
        SecretKind.TOKEN,
        _r(r"https://hooks\.slack\.com/services/[A-Za-z0-9/_\-]+"),
        API_KEY,
        needles=("https://hooks.slack.com/services/",),
    ),
    Rule(
        "stripe_key",
        SecretKind.API_KEY,
        _r(r"\b(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,}"),
        API_KEY,
        needles=("_live_", "_test_"),
    ),
    Rule(
        "gitlab_pat",
        SecretKind.TOKEN,
        _r(r"\bglpat-[A-Za-z0-9_.\-]{20,}(?<![.])"),
        API_KEY,
        needles=("glpat-",),
    ),
    Rule(
        "huggingface_token",
        SecretKind.TOKEN,
        _r(r"\bhf_[A-Za-z0-9]{20,}\b"),
        API_KEY,
        needles=("hf_",),
    ),
    Rule(
        "gcp_oauth_token",
        SecretKind.TOKEN,
        _r(r"\bya29\.[A-Za-z0-9_\-.]{20,}(?<![.])"),
        BEARER_TOKEN,
        needles=("ya29.",),
    ),
    Rule(
        "npm_auth_token",
        SecretKind.API_KEY,
        _r(r"(?i)_authToken\s*[:=]\s*[\"']?(?!\$[A-Z_][A-Z0-9_]*\b)((?:\$(?!\{)|[^\s\"'$<>{}]){12,})"),
        API_KEY,
        group=1,
        needles_ci=("_authtoken",),
    ),
    Rule(
        "assignment_secret",
        SecretKind.PASSWORD,
        _r(
            r"(?i)(?<![A-Za-z0-9])(?:api[_-]?key|secret[_-]?key|client[_-]?secret|access[_-]?token|"
            r"auth[_-]?token|pgpassword|db[_-]?pass(?:word)?|password|passwd|pwd)\b[\"']?\s*[:=]\s*[\"']?"
            r"((?:\$(?!\{)|[^\s\"'$<>{}(),;]){8,})"
        ),
        PASSWORD,
        group=1,
        validator=_secretish,
        needles_ci=("api", "secret", "token", "pass", "pwd"),
    ),
    Rule(
        "generic_token_assignment",
        SecretKind.PASSWORD,
        _r(_GEN_KEY + r"\s*((?:\$(?!\{)|[^\s\"'$<>{}(),;]){12,})"),
        PASSWORD,
        group=1,
        validator=_token_secretish,
        needles_ci=_GEN_KEY_NEEDLES,
    ),
    Rule(
        "generic_token_assignment",
        SecretKind.PASSWORD,
        _r(_GEN_KEY + r'\s*"([^"\r\n]{10,})"'),
        PASSWORD,
        group=1,
        validator=_token_secretish,
        needles_ci=_GEN_KEY_NEEDLES,
    ),
    Rule(
        "generic_token_assignment",
        SecretKind.PASSWORD,
        _r(_GEN_KEY + r"\s*'([^'\r\n]{10,})'"),
        PASSWORD,
        group=1,
        validator=_token_secretish,
        needles_ci=_GEN_KEY_NEEDLES,
    ),
)

INFRA_CORE_RULES: tuple[Rule, ...] = (
    Rule(
        "private_ipv4",
        SecretKind.IP_ADDRESS,
        _r(
            rf"(?<![\d.])(?:10\.{_OCTET}\.{_OCTET}\.{_OCTET}"
            rf"|172\.(?:1[6-9]|2\d|3[01])\.{_OCTET}\.{_OCTET}"
            rf"|192\.168\.{_OCTET}\.{_OCTET}"
            rf"|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.{_OCTET}\.{_OCTET}"
            rf"|169\.254\.{_OCTET}\.{_OCTET})(?!\d|\.\d)"
        ),
        PRIVATE_IP,
        needles=("10.", "172.", "192.168.", "100.", "169.254."),
    ),
    Rule(
        "ipv6_ula",
        SecretKind.IP_ADDRESS,
        _r(
            r"(?i)(?<![0-9a-f:])(?:fd|fc)[0-9a-f]{2}:[0-9a-f:]*:[0-9a-f:]*"
            r"(?:/\d{1,3})?(?![0-9a-f:/])"
        ),
        PRIVATE_IP,
        needles_ci=("fd", "fc"),
    ),
    Rule(
        "wsl_home_path",
        SecretKind.PERSONAL_PATH,
        _r(
            r"(?i)(?:\\{2,4}|/{2})wsl(?:\.localhost|\$)(?:\\{1,2}|/)[^\\/\s]+"
            r"(?:\\{1,2}|/)(?:home|mnt(?:\\{1,2}|/)[a-z](?:\\{1,2}|/)Users)"
            r"(?:\\{1,2}|/)(?!<)[A-Za-z0-9._\-]+"
        ),
        USER_HOME,
        needles_ci=("wsl",),
    ),
    Rule(
        "windows_home_path",
        SecretKind.PERSONAL_PATH,
        _r(r"(?i)\b[A-Z]:(?:\\\\?|/)Users(?:\\\\?|/)(?!<)[A-Za-z0-9._\-]+"),
        USER_HOME,
        needles_ci=("users",),
    ),
    Rule(
        "posix_home_path",
        SecretKind.PERSONAL_PATH,
        _r(
            r"(?<![\w.~])(?:(?:/mnt/[a-zA-Z])?(?:/(?:home|Users)/(?!<)[A-Za-z0-9._\-]+"
            r"|/root(?![A-Za-z0-9._\-]))|~[a-zA-Z_][a-zA-Z0-9._\-]*(?=/))"
        ),
        USER_HOME,
        needles=("/home/", "/Users/", "/root", "~"),
    ),
)

HOST_RULES: tuple[Rule, ...] = (
    Rule(
        "private_hostname",
        SecretKind.HOST,
        _r(
            r"(?i)\b(?:[a-z0-9-]+\.)+"
            r"(?:localdomain|local|lan|internal|corp|intranet|home\.arpa|ts\.net|home(?!\s*\())\b"
        ),
        PRIVATE_HOST,
        needles_ci=(".local", ".lan", ".internal", ".corp", ".intranet", ".home", ".ts.net"),
    ),
)

INFRA_RULES: tuple[Rule, ...] = INFRA_CORE_RULES + HOST_RULES
SECRET_RULES: tuple[Rule, ...] = CREDENTIAL_RULES + INFRA_CORE_RULES

__all__ = [
    "API_KEY",
    "BEARER_TOKEN",
    "CREDENTIAL_RULES",
    "DB_PASSWORD",
    "HOST_RULES",
    "INFRA_CORE_RULES",
    "INFRA_RULES",
    "PASSWORD",
    "PRIVATE_HOST",
    "PRIVATE_IP",
    "PRIVATE_KEY",
    "SECRET_RULES",
    "USER_HOME",
    "Rule",
]
