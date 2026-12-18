"""scripts/check_hygiene.py: clean repo passes; planted synthetic violations are caught.

Every planted literal is assembled at runtime so this file itself stays clean.
"""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import tarfile
import zipfile
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]

HOME_LEAK = "/" + "home" + "/" + "realperson42" + "/project"
WIN_LEAK = "C:" + "\\" + "Users" + "\\" + "realperson42"
LAN_IP = "192." + "168." + "7.42"
TOKEN = "gh" + "p_" + "a1B2" * 8
KEY_HEADER = "-----BEGIN RSA " + "PRIVATE KEY-----"


@pytest.fixture(scope="module")
def hygiene() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "check_hygiene", ROOT / "scripts" / "check_hygiene.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve annotations via sys.modules
    spec.loader.exec_module(module)
    return module


def _report(
    hygiene: ModuleType, capsys: pytest.CaptureFixture[str], *argv: str
) -> tuple[int, dict]:
    code = hygiene.main([*argv, "--json"])
    return code, json.loads(capsys.readouterr().out)


def _repo(tmp_path: Path, deps: str = "[]") -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "pyproject.toml").write_text(f'[project]\nname = "x"\ndependencies = {deps}\n')
    (repo / "ok.md").write_text(
        "Use /home/<user>/.config or <USER_HOME>; loopback 127.0.0.1; docs 192.0.2.10, "
        "198.51.100.7, 203.0.113.9; version 10.2.3.\n",
        encoding="utf-8",
    )
    return repo


def test_repository_is_clean(hygiene: ModuleType, capsys: pytest.CaptureFixture[str]) -> None:
    code, report = _report(hygiene, capsys, "--root", str(ROOT))
    assert code == 0, report["violations"]
    assert report["ok"] is True and report["scanned"]["repo_files"] > 50


def test_clean_synthetic_repo_passes(hygiene, capsys, tmp_path: Path) -> None:
    code, report = _report(hygiene, capsys, "--root", str(_repo(tmp_path)))
    assert code == 0 and report["violations"] == []


def test_planted_violations_are_caught(hygiene, capsys, tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    (repo / "big.py").write_text("x = 1\n" * 2500, encoding="utf-8")
    (repo / "leak.md").write_text(
        f"path {HOME_LEAK}\nwin {WIN_LEAK}\nlan {LAN_IP}\ntoken {TOKEN}\n{KEY_HEADER}\n",
        encoding="utf-8",
    )
    (repo / "secrets.env").write_text("", encoding="utf-8")
    (repo / ".env").write_text("", encoding="utf-8")
    code, report = _report(hygiene, capsys, "--root", str(repo))
    rules = {(v["rule"], v["location"]) for v in report["violations"]}
    assert code == 1 and report["ok"] is False
    assert not any(loc == "big.py" for _, loc in rules)
    for rule in ("home_path", "private_ip", "token:github_token", "token:private_key"):
        assert (rule, "leak.md") in rules, rule
    assert ("forbidden_file", ".env") in rules
    assert sum(1 for r, loc in rules if r == "home_path") >= 1
    dumped = json.dumps(report)
    assert TOKEN not in dumped and HOME_LEAK not in dumped and LAN_IP not in dumped


def test_dependencies_and_denylist(hygiene, capsys, tmp_path, monkeypatch) -> None:
    repo = _repo(tmp_path, deps='["requests"]')
    term = "acme" + "-internal"
    (repo / "notes.md").write_text(f"Ship it to {term.upper()} tomorrow\n", encoding="utf-8")
    monkeypatch.setenv(hygiene.ENV_DENYLIST, term)
    code, report = _report(hygiene, capsys, "--root", str(repo))
    rules = {v["rule"] for v in report["violations"]}
    assert code == 1 and {"dependencies", "denylist"} <= rules
    assert term not in json.dumps(report).lower()
    deny_file = tmp_path / "deny.txt"
    deny_file.write_text("# private terms\nother-term\n", encoding="utf-8")
    monkeypatch.delenv(hygiene.ENV_DENYLIST)
    assert hygiene.load_denylist(str(deny_file), env={}) == ["other-term"]


def _wheel(path: Path, members: dict[str, str]) -> None:
    with zipfile.ZipFile(path, "w") as zf:
        for name, text in members.items():
            zf.writestr(name, text)


def _sdist(path: Path, members: dict[str, bytes]) -> None:
    with tarfile.open(path, "w:gz") as tf:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))


def test_dist_artifacts_are_inspected(hygiene, capsys, tmp_path: Path) -> None:
    clean = tmp_path / "clean"
    clean.mkdir()
    meta = "Metadata-Version: 2.4\nName: x\nRequires-Dist: lancedb>=0.10; extra == 'lancedb'\n"
    _wheel(
        clean / "x-0.1-py3-none-any.whl",
        {"x/__init__.py": "VALUE = 1\n", "x-0.1.dist-info/METADATA": meta},
    )
    _sdist(clean / "x-0.1.tar.gz", {"x-0.1/x/__init__.py": b"VALUE = 1\n"})
    code, report = _report(hygiene, capsys, "--dist", str(clean), "--dist-only")
    assert code == 0 and report["scanned"]["dist_members"] == 3

    dirty = tmp_path / "dirty"
    dirty.mkdir()
    _wheel(
        dirty / "x-0.1-py3-none-any.whl",
        {
            "x/leak.py": f"BASE = {HOME_LEAK!r}\n",
            "x/.env.production": "sensitive configuration",
            "x-0.1.dist-info/METADATA": "Name: x\nRequires-Dist: requests\n",
        },
    )
    _sdist(
        dirty / "x-0.1.tar.gz",
        {
            "x-0.1/state/blackboard.sqlite": b"SQLite format 3\x00",
            "x-0.1/conf.txt": f"host = {LAN_IP}\n".encode(),
        },
    )
    code, report = _report(hygiene, capsys, "--dist", str(dirty), "--dist-only")
    rules = {v["rule"] for v in report["violations"]}
    assert code == 1
    assert {"home_path", "dependencies", "forbidden_file", "private_ip"} <= rules


def test_empty_dist_dir_is_a_violation(hygiene, capsys, tmp_path: Path) -> None:
    code, report = _report(hygiene, capsys, "--dist", str(tmp_path), "--dist-only")
    assert code == 1 and report["violations"][0]["rule"] == "dist"


def test_oversized_members_are_streamed_and_flagged(
    hygiene: ModuleType, capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(hygiene, "MAX_SCAN_BYTES", 4096)
    monkeypatch.setattr(hygiene, "CHUNK_BYTES", 512)
    reads: list[int] = []

    class _Spy(io.BytesIO):
        def read(self, size: int | None = -1) -> bytes:
            reads.append(-1 if size is None else size)
            return super().read(size)

    data, more = hygiene.read_capped(_Spy(b"x" * 10_000))
    assert more is True and len(data) == 4096
    assert all(0 < n <= 512 for n in reads)  # chunked, never one unbounded read
    assert hygiene.read_capped(io.BytesIO(b"abc")) == (b"abc", False)

    repo = _repo(tmp_path)
    (repo / "big.log").write_text("routine line\n" * 1000, encoding="utf-8")
    (repo / "blob.bin").write_bytes(b"\x00\x01" * 4000)
    code, report = _report(hygiene, capsys, "--root", str(repo))
    flagged = {v["location"] for v in report["violations"] if v["rule"] == "oversized_text"}
    assert code == 1 and flagged == {"big.log"}  # oversized binaries are not text

    dist = tmp_path / "dist"
    dist.mkdir()
    huge_text = f"pad\n{'z' * 5000}\nhost = {LAN_IP}\n"  # the leak sits past the bound
    _wheel(dist / "x-0.1-py3-none-any.whl", {"x/data.txt": huge_text, "x/ok.py": "A = 1\n"})
    _sdist(dist / "x-0.1.tar.gz", {"x-0.1/notes.md": huge_text.encode()})
    code, report = _report(hygiene, capsys, "--dist", str(dist), "--dist-only")
    rules = [(v["rule"], v["location"].split("!")[-1]) for v in report["violations"]]
    assert code == 1
    assert ("oversized_text", "x/data.txt") in rules
    assert ("oversized_text", "x-0.1/notes.md") in rules


def test_public_mode_rejects_site_package_paths_digests_and_transcripts(hygiene, tmp_path, capsys):
    repo = _repo(tmp_path)
    for name in [
        "src/aitopsy/_deployment/__init__.py",
        "tests/deployment/test_local.py",
        "private/adapter.py",
        "docs/transcript_full.jsonl",
        "notes/.env.local",
        "state/board.sqlite-shm",
    ]:
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# private", encoding="utf-8")
    policy = repo / "src/aitopsy/policy"
    policy.mkdir()
    (policy / "filter.py").write_text('TERM = "' + "a" * 64 + '"', encoding="utf-8")
    code, report = _report(hygiene, capsys, "--root", str(repo), "--public")
    assert code == 1
    assert {v["rule"] for v in report["violations"]} >= {
        "deployment_member",
        "policy_digest",
        "forbidden_file",
    }


def test_public_gate_applies_to_archive_names_and_private_network_literals(
    hygiene, tmp_path, capsys
):
    secret_term = "synthetic" + "deployment"
    _wheel(
        tmp_path / "demo-0.1-py3-none-any.whl",
        {
            "aitopsy/_deployment/__init__.py": "# local",
            f"aitopsy/{secret_term}.py": "example",
            "aitopsy/notes.txt": (
                "node."
                + "tail123"
                + ".ts.net\n100."
                + "88.3.4\n"
                + "fdab"
                + ":1234::42\n"
                + "/mnt/c/"
                + "Users/privateperson/a\n"
                + "name@"
                + "my-private-mail.org\n"
            ),
        },
    )
    deny = tmp_path / "deny.txt"
    deny.write_text(secret_term, encoding="utf-8")
    code, report = _report(
        hygiene,
        capsys,
        "--dist",
        str(tmp_path),
        "--dist-only",
        "--public",
        "--denylist-file",
        str(deny),
    )
    assert code == 1
    rules = [v["rule"] for v in report["violations"]]
    assert rules.count("private_ip") == 2
    assert {"denylist", "home_path", "private_host", "deployment_member", "email"} <= set(rules)
    assert secret_term not in json.dumps(report)
