#!/usr/bin/env python3
"""Stdlib-only OSS hygiene gate for the aitopsy repository and its built artifacts.

Checks (repo mode, and every member of ``--dist`` wheels / sdists):

* ``--public`` rejects site-specific packages, private policy fingerprints,
  personal addresses, private network literals and non-portable archive members;
* ``[project].dependencies == []`` in ``pyproject.toml`` (and no unconditional
  ``Requires-Dist`` in wheel metadata);
* no hardcoded personal home paths (template placeholders such as ``/home/<user>``
  or ``<USER_HOME>`` are fine);
* no RFC1918 private IPv4 literals (loopback and RFC 5737 documentation ranges
  are fine);
* no credential-shaped tokens or private-key blocks;
* no user-local denylisted terms, read from ``--denylist-file`` and/or the
  ``AITOPSY_HYGIENE_DENYLIST`` environment variable (a file path, or a
  comma-separated list of terms). Terms are never echoed in full;
* no text file larger than the scan bound (``oversized_text``): files and archive
  members are streamed in chunks and never read past the bound, and an oversized
  text-like file is flagged instead of silently skipped (oversized binaries pass).

Exit code 0 when clean, 1 when any violation is found (2 on usage errors).
"""

from __future__ import annotations

import argparse
import fnmatch
import ipaddress
import json
import os
import re
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import BinaryIO

MAX_SCAN_BYTES = 4 * 1024 * 1024
CHUNK_BYTES = 64 * 1024
PROBE_BYTES = 8192
TEXT_SUFFIXES = (
    ".py", ".pyi", ".sql", ".sh", ".txt", ".md", ".rst", ".json", ".jsonl", ".toml", ".cfg",
    ".ini", ".yaml", ".yml", ".csv", ".tsv", ".log", ".env", ".html", ".xml", ".js", ".ts",
)  # fmt: skip
ENV_DENYLIST = "AITOPSY_HYGIENE_DENYLIST"
SKIP_DIRS = frozenset(
    {
        ".git",
        ".serena",
        ".workflow",
        ".venv",
        "venv",
        "dist",
        "build",
        "__pycache__",
        ".ruff_cache",
        ".pytest_cache",
        ".mypy_cache",
        ".tox",
        "node_modules",
        ".aitopsy",
        "inbox",
    }
)
FORBIDDEN_MEMBERS = (
    "*.sqlite",
    "*.sqlite-*",
    "*.sqlite3",
    "*.db",
    "*.db-*",
    ".env",
    ".env.*",
    "*.pem",
    "id_rsa*",
    "*.key",
    "*.pfx",
    "*.p12",
    "transcript*.jsonl",
    "conversations.json",
    "*.jsonl.gz",
    "*.pyc",
)
# Generic, non-identifying account names allowed after /home/ or /Users/.
GENERIC_USERS = frozenset(
    {
        "user",
        "username",
        "name",
        "someuser",
        "someone",
        "you",
        "me",
        "example",
        "runner",
        "test",
        "testuser",
        "dev",
        "alice",
        "bob",
        "shared",
        "public",
    }
)

HOME_PATH = re.compile(r"/(?:home|Users)/([A-Za-z0-9][A-Za-z0-9._-]*)")
WIN_HOME = re.compile(r"\b[A-Za-z]:(?:\\{1,2}|/)Users(?:\\{1,2}|/)([A-Za-z0-9][A-Za-z0-9._-]*)")
_OCTET = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
PRIVATE_IP = re.compile(
    rf"(?<![\d.])(?:192\.168\.{_OCTET}\.{_OCTET}|10\.{_OCTET}\.{_OCTET}\.{_OCTET}"
    rf"|172\.(?:1[6-9]|2\d|3[01])\.{_OCTET}\.{_OCTET})(?![\d.]*\d)"
)
_CARRIER_IP = re.compile(
    rf"(?<![\d.])100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.{_OCTET}\.{_OCTET}(?![\d.])"
)
_ULA = re.compile(r"(?i)(?<!\w)f[cd][0-9a-f]{2}:[a-f0-9:]{2,38}(?!\w)")
_PRIVATE_HOST = re.compile(r"(?i)\b[\w-]+\.[\w-]+\.ts\.net\b")
_EMAIL = re.compile(r"(?i)\b([\w.%+-]+)@((?:[a-z0-9-]+\.)+[a-z]{2,})\b")
_POLICY_DIGEST = re.compile(r"(?i)\b[0-9a-f]{64}\b")
TOKEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("github_token", re.compile(r"\bghp_[A-Za-z0-9]{20,}")),
    ("api_key", re.compile(r"\bsk-(?:proj-|ant-|live-)?[A-Za-z0-9_-]{16,}")),
    (
        "service_token",
        re.compile(r"\b(?:github_pat_|gh[ousr]_|glpat-|xox[baprs]-|pypi-)[\w.-]{20,}"),
    ),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("aws_access_key", re.compile(r"AKIA[0-9A-Z]{16}")),
    ("private_key", re.compile("-----BEGIN [A-Z ]*" + "PRIVATE KEY-----")),
)


@dataclass(frozen=True, slots=True)
class Violation:
    rule: str
    location: str
    line: int
    detail: str


def mask(text: str) -> str:
    """Redact a matched value so reports never re-leak it."""
    return text[:4] + "***" if len(text) > 4 else "***"


def load_denylist(path: str | None, env: dict[str, str] | None = None) -> list[str]:
    environ = os.environ if env is None else env
    terms: list[str] = []
    sources: list[str] = []
    if path:
        sources.append(Path(path).read_text(encoding="utf-8"))
    raw = environ.get(ENV_DENYLIST, "").strip()
    if raw:
        candidate = Path(raw).expanduser()
        sources.append(
            candidate.read_text(encoding="utf-8")
            if "," not in raw and "\n" not in raw and candidate.is_file()
            else raw
        )
    for blob in sources:
        for item in re.split(r"[,\n]", blob):
            term = item.strip()
            if term and not term.startswith("#"):
                terms.append(term.lower())
    return sorted(set(terms))


def scan_text(location: str, text: str, denylist: Iterable[str] = ()) -> list[Violation]:
    """Content rules applied to one decoded text file."""
    found: list[Violation] = []
    deny = tuple(denylist)
    for lineno, line in enumerate(text.splitlines(), start=1):
        for regex in (HOME_PATH, WIN_HOME):
            for m in regex.finditer(line):
                if m.group(1).lower() not in GENERIC_USERS:
                    found.append(Violation("home_path", location, lineno, mask(m.group(0))))
        for m in PRIVATE_IP.finditer(line):
            found.append(Violation("private_ip", location, lineno, mask(m.group(0))))
        for name, regex in TOKEN_PATTERNS:
            for m in regex.finditer(line):
                found.append(Violation(f"token:{name}", location, lineno, mask(m.group(0))))
        if deny:
            lowered = line.lower()
            for idx, term in enumerate(deny):
                if term in lowered:
                    found.append(Violation("denylist", location, lineno, f"term #{idx + 1}"))
    return found


def _public_rules(location: str, text: str) -> list[Violation]:
    path = location.split("!", 1)[-1].replace("\\", "/").lower()
    parts = path.split("/")
    found: list[Violation] = []
    if (
        set(parts) & {"_deployment", ".workflow", ".aitopsy", ".serena", ".git", "private"}
        or "tests/deployment/" in path
    ):
        found.append(Violation("deployment_member", location, 0, "private build material"))
    if path.startswith("/") or ".." in parts or re.match(r"^[a-z]:", path):
        found.append(Violation("unsafe_path", location, 0, "non-relative member"))
    policy = "aitopsy/policy/" in path and path.endswith(".py")
    for number, line in enumerate(text.splitlines(), start=1):
        if policy and _POLICY_DIGEST.search(line):
            found.append(Violation("policy_digest", location, number, "review embedded digest"))
        for regex, kind in ((_CARRIER_IP, "private_ip"), (_PRIVATE_HOST, "private_host")):
            if regex.search(line):
                found.append(Violation(kind, location, number, "private address"))
        for match in _ULA.finditer(line):
            try:
                ipaddress.IPv6Address(match.group())
            except ValueError:
                continue
            found.append(Violation("private_ip", location, number, "IPv6 ULA"))
        for user, domain in _EMAIL.findall(line):
            suffix = domain.lower().split(".")
            if (
                "example" in suffix
                or suffix[-1] in {"invalid", "test"}
                or (user.lower() == "git" and domain.lower() == "github.com")
            ):
                continue
            found.append(Violation("email", location, number, "non-example address"))
    return found


def check_name(location: str) -> list[Violation]:
    base = location.replace("\\", "/").rsplit("/", 1)[-1]
    base = base.casefold()
    if base == ".env.example":
        return []
    if any(fnmatch.fnmatch(base, pat) for pat in FORBIDDEN_MEMBERS):
        return [Violation("forbidden_file", location, 0, base)]
    return []


def decode(data: bytes) -> str | None:
    if b"\x00" in data[:8192]:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("latin-1")


def read_capped(handle: BinaryIO, limit: int | None = None) -> tuple[bytes, bool]:
    """Read at most ``limit`` bytes in chunks; ``True`` when more data remained."""
    limit = MAX_SCAN_BYTES if limit is None else limit
    chunks: list[bytes] = []
    total = 0
    while total <= limit:
        chunk = handle.read(min(CHUNK_BYTES, limit + 1 - total))
        if not chunk:
            return b"".join(chunks), False
        chunks.append(chunk)
        total += len(chunk)
    return b"".join(chunks)[:limit], True


def looks_textual(location: str, head: bytes) -> bool:
    return location.lower().endswith(TEXT_SUFFIXES) or b"\x00" not in head[:PROBE_BYTES]


def check_oversized(location: str, head: bytes) -> list[Violation]:
    """An oversized text-like file cannot be vetted: flag it rather than skip it."""
    found = check_name(location)
    if looks_textual(location, head):
        detail = f"> {MAX_SCAN_BYTES} bytes of text; too large to scan"
        found.append(Violation("oversized_text", location, 0, detail))
    return found


def check_blob(
    location: str,
    data: bytes,
    denylist: Iterable[str],
    *,
    oversized: bool = False,
    public: bool = False,
) -> list[Violation]:
    name_issues = scan_text("<redacted member>", location, denylist)
    if name_issues:
        return name_issues
    if oversized or len(data) > MAX_SCAN_BYTES:
        found = check_oversized(location, data[:PROBE_BYTES])
        if public and not found:
            found.append(Violation("oversized_binary", location, 0, "unscannable member"))
        return found
    found = check_name(location)
    text = decode(data)
    if public:
        found.extend(_public_rules(location, text or ""))
        if text is None:
            found.append(Violation("binary", location, 0, "unscannable binary"))
    if text is not None:
        found.extend(scan_text(location, text, denylist))
    return found


# -- repo mode ------------------------------------------------------------------------
def repo_files(root: Path) -> list[Path]:
    """Tracked + untracked-not-ignored files (git), or a filtered walk without git."""
    try:
        # A release export can sit inside the ignored dist/ of another checkout.
        # Only the repository owning this exact root may supply its inventory.
        owner = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=root,
            capture_output=True,
            check=True,
            text=True,
        )
        if Path(owner.stdout.strip()).resolve() != root.resolve():
            raise OSError("the selected directory is a source snapshot")
        proc = subprocess.run(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            cwd=root,
            capture_output=True,
            check=True,
        )
        names = [n for n in proc.stdout.decode("utf-8").split("\0") if n]
        return sorted(root / n for n in names if (root / n).is_file())
    except (OSError, subprocess.CalledProcessError):
        pass
    out: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames if d not in SKIP_DIRS and not d.endswith(".egg-info")
        )
        out.extend(Path(dirpath) / f for f in sorted(filenames))
    return out


def check_pyproject(root: Path) -> list[Violation]:
    path = root / "pyproject.toml"
    if not path.is_file():
        return [Violation("pyproject", "pyproject.toml", 0, "missing pyproject.toml")]
    deps = tomllib.loads(path.read_text(encoding="utf-8")).get("project", {}).get("dependencies")
    if deps != []:
        return [Violation("dependencies", "pyproject.toml", 0, f"dependencies={deps!r}")]
    return []


def check_repo(
    root: Path, denylist: Iterable[str], *, public: bool = False
) -> tuple[list[Violation], int]:
    deny = tuple(denylist)
    violations = check_pyproject(root)
    files = repo_files(root)
    for path in files:
        rel = path.relative_to(root).as_posix()
        if path.is_symlink():
            violations.append(Violation("symlink", rel, 0, "link not scanned"))
            continue
        try:
            with path.open("rb") as handle:
                data, oversized = read_capped(handle)
        except OSError as exc:
            violations.append(Violation("unreadable", rel, 0, str(exc)))
            continue
        violations.extend(check_blob(rel, data, deny, oversized=oversized, public=public))
    return violations, len(files)


# -- dist mode ------------------------------------------------------------------------
def _wheel_members(path: Path) -> Iterator[tuple[str, bytes, bool]]:
    """``(name, capped_bytes, oversized)``; members stream in chunks, never fully."""
    with zipfile.ZipFile(path) as zf:
        for info in zf.infolist():
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise zipfile.BadZipFile("unsupported symlink in wheel")
            if not info.is_dir():
                with zf.open(info) as handle:
                    data, oversized = read_capped(handle)
                yield info.filename, data, oversized


def _tar_members(path: Path) -> Iterator[tuple[str, bytes, bool]]:
    with tarfile.open(path, mode="r:*") as tf:
        for member in tf:
            if not member.isdir() and not member.isfile():
                raise tarfile.TarError("unsupported link or device in source archive")
            if member.isfile():
                handle = tf.extractfile(member)
                if handle is not None:
                    with handle:
                        data, oversized = read_capped(handle)
                    yield member.name, data, oversized


def check_wheel_metadata(location: str, text: str) -> list[Violation]:
    found = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if line.startswith("Requires-Dist:") and "extra ==" not in line:
            found.append(Violation("dependencies", location, lineno, line.strip()))
    return found


def check_dist(
    dist_dir: Path, denylist: Iterable[str], *, public: bool = False
) -> tuple[list[Violation], int]:
    deny = tuple(denylist)
    violations: list[Violation] = []
    artifacts = sorted(
        p for p in dist_dir.iterdir() if p.name.endswith((".whl", ".tar.gz", ".tgz", ".tar"))
    )
    if not artifacts:
        return [Violation("dist", str(dist_dir.name), 0, "no .whl / .tar.gz artifacts")], 0
    members = 0
    for artifact in artifacts:
        reader = _wheel_members if artifact.suffix == ".whl" else _tar_members
        try:
            for name, data, oversized in reader(artifact):
                members += 1
                location = f"{artifact.name}!{name}"
                violations.extend(
                    check_blob(location, data, deny, oversized=oversized, public=public)
                )
                if name.endswith(".dist-info/METADATA") and not oversized:
                    violations.extend(check_wheel_metadata(location, decode(data) or ""))
        except (OSError, zipfile.BadZipFile, tarfile.TarError) as exc:
            violations.append(Violation("dist", artifact.name, 0, f"unreadable: {exc}"))
    return violations, members


# -- CLI ------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default=None, help="repository root (default: script's repo)")
    parser.add_argument("--dist", default=None, help="also inspect built .whl / .tar.gz files")
    parser.add_argument("--public", action="store_true", help="enforce portable release rules")
    parser.add_argument("--dist-only", action="store_true", help="skip the repo scan")
    parser.add_argument("--denylist-file", default=None, help="user-local private terms")
    parser.add_argument("--json", action="store_true", help="emit a JSON report")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.dist_only and not args.dist:
        print("check_hygiene: --dist-only requires --dist", file=sys.stderr)
        return 2
    root = Path(args.root).resolve() if args.root else Path(__file__).resolve().parents[1]
    try:
        denylist = load_denylist(args.denylist_file)
    except OSError as exc:
        print(f"check_hygiene: cannot read denylist: {exc}", file=sys.stderr)
        return 2
    violations: list[Violation] = []
    scanned: dict[str, int] = {}
    if not args.dist_only:
        found, count = check_repo(root, denylist, public=args.public)
        violations.extend(found)
        scanned["repo_files"] = count
    if args.dist:
        dist_dir = Path(args.dist)
        if not dist_dir.is_dir():
            print(f"check_hygiene: --dist directory not found: {dist_dir}", file=sys.stderr)
            return 2
        found, count = check_dist(dist_dir, denylist, public=args.public)
        violations.extend(found)
        scanned["dist_members"] = count
    ok = not violations
    if args.json:
        report = {
            "ok": ok,
            "scanned": scanned,
            "denylist_terms": len(denylist),
            "violations": [asdict(v) for v in violations],
        }
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        for v in violations:
            print(f"{v.location}:{v.line}: [{v.rule}] {v.detail}")
        status = "clean" if ok else f"{len(violations)} violation(s)"
        print(f"hygiene: {status} ({', '.join(f'{k}={n}' for k, n in scanned.items())})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
