"""Wave 1 JSON schema, packaging, and CLI spine contract tests."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from aitopsy import cli
from aitopsy.domain import ENTRY_POINT_GROUPS
from aitopsy.domain.artifact import ArtifactKind, FoldOpKind
from aitopsy.domain.backend import ReceiptStatus
from aitopsy.domain.coverage import TERMINAL_STATES
from aitopsy.domain.utilization import ActuatorId, DetectorId
from aitopsy.errors import ExitCode

ROOT = Path(__file__).resolve().parents[2]
SCHEMA_DIR = ROOT / "schemas" / "v1"


# -- schemas & packaging --------------------------------------------------------------
def _schema(name: str) -> dict:
    return json.loads((SCHEMA_DIR / name).read_text(encoding="utf-8"))


def _refs(node: object) -> list[str]:
    if isinstance(node, dict):
        return [v for k, v in node.items() if k == "$ref"] + [
            r for v in node.values() for r in _refs(v)
        ]
    return [r for v in node for r in _refs(v)] if isinstance(node, list) else []


def test_json_schemas_are_valid_and_match_domain() -> None:
    names = [
        "cli.json",
        "manifest.json",
        "map-v1.json",
        "fold-v1.json",
        "artifact.json",
        "proposal.json",
        "sink-receipt.json",
    ]
    ids = set()
    for name in names:
        doc = _schema(name)
        assert doc["$schema"] == "https://json-schema.org/draft/2020-12/schema"
        assert doc["type"] == "object" and doc["$id"].startswith("urn:aitopsy:schema:v1:")
        ids.add(doc["$id"])
        for ref in _refs(doc):
            assert ref.startswith("#/$defs/") and ref.split("/")[-1] in doc["$defs"], ref
    assert len(ids) == len(names)
    map_states = _schema("map-v1.json")["$defs"]["terminalState"]["enum"]
    assert set(map_states) == {s.value for s in TERMINAL_STATES}
    assert set(_schema("artifact.json")["properties"]["kind"]["enum"]) == {
        k.value for k in ArtifactKind
    }
    fold_kinds = _schema("fold-v1.json")["$defs"]["op"]["properties"]["kind"]["enum"]
    assert set(fold_kinds) == {k.value for k in FoldOpKind}
    proposal = _schema("proposal.json")["properties"]
    assert set(proposal["detector"]["enum"]) == {d.value for d in DetectorId}
    assert set(proposal["actuator"]["enum"]) == {a.value for a in ActuatorId}
    receipt = _schema("sink-receipt.json")["properties"]["status"]["enum"]
    assert set(receipt) == {s.value for s in ReceiptStatus}
    cli_schema = _schema("cli.json")["$defs"]
    assert set(cli_schema["error"]["properties"]["exit_code"]["enum"]) == {
        int(c) for c in ExitCode if c != 0
    }
    assert set(cli_schema["command"]["enum"]) - {None} == set(cli.PLANNED_COMMANDS)


def test_pyproject_contract() -> None:
    meta = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert meta["project"]["dependencies"] == []
    assert meta["project"]["scripts"]["aitopsy"] == "aitopsy.cli:main"
    assert set(ENTRY_POINT_GROUPS.values()) <= set(meta["project"]["entry-points"])
    assert {
        "protobuf",
        "local-embed",
        "qdrant",
        "pgvector",
        "lancedb",
        "llamaindex",
        "eval",
    } <= set(meta["project"]["optional-dependencies"])


# -- CLI spine ----------------------------------------------------------------------
def _cli(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    return cli.run(list(argv), out=out, err=err), out.getvalue(), err.getvalue()


def test_cli_help_and_json_contract(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.build_parser().parse_args(["--help"])
    assert exc.value.code == 0
    state = str(tmp_path / "state")
    code, out, _ = _cli("next", "--json", "--state-dir", state)
    payload = json.loads(out)
    assert code == 0 and payload["ok"] is True and payload["command"] == "next"
    assert payload["data"]["state"] == "S0_BOOTSTRAP"
    assert payload["data"]["blocking_question"]["id"] == "bootstrap_ack"
    code, out, _ = _cli("--json", "show", "c:0-0#0-1@abcdef12", "--state-dir", state)
    assert code == 2 and json.loads(out)["command"] == "show"
    code, out, _ = _cli("--json", "verify", "--level", "bogus")
    assert code == 2 and json.loads(out)["error"]["code"] == "usage_error"
    code, out, _ = _cli("--json")
    assert code == 2 and "commands" in json.loads(out)["error"]["details"]
    code, out, _ = _cli("next", "--json", "--config", str(tmp_path / "absent.toml"))
    assert code == 2 and json.loads(out)["error"]["code"] == "config_error"
    code, out, _ = _cli("doctor", "--json", "--state-dir", state)
    assert code == 0 and json.loads(out)["data"]["status"] in {"pass", "warn"}
    roots = tmp_path / "roots"
    roots.mkdir()
    code, out, _ = _cli("probe", "--json", "--offline", "--root", str(roots), "--state-dir", state)
    assert code == 0 and json.loads(out)["data"]["summary"]["stores"] == 0


def test_real_commands_registered_and_placeholders_still_structured() -> None:
    import argparse

    from aitopsy.errors import CommandNotImplementedError

    parser = cli.build_parser()
    sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    assert set(sub.choices) == set(cli.PLANNED_COMMANDS)
    for name, command in sub.choices.items():
        handler = command.get_default("handler")
        assert handler.__module__.startswith("aitopsy.commands"), name

    with pytest.raises(CommandNotImplementedError) as err:
        cli._placeholder("doctor")(argparse.Namespace(), None)  # type: ignore[arg-type]
    assert err.value.details == {
        "command": "doctor",
        "version": cli.__version__,
        "status": "planned",
    }

    root = argparse.ArgumentParser()
    placeholders = root.add_subparsers(dest="command")
    cli._register_placeholders(placeholders, skip={"next"})
    assert set(placeholders.choices) == set(cli.PLANNED_COMMANDS) - {"next"}
    args = root.parse_args(["verify", "--level", "all"])
    with pytest.raises(CommandNotImplementedError):
        args.handler(args, None)


def test_cli_entrypoint_subprocess(tmp_path: Path) -> None:
    roots = tmp_path / "roots"
    roots.mkdir()
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from aitopsy.cli import main; sys.exit(main())",
            "--json",
            "probe",
            "--offline",
            "--root",
            str(roots),
            "--state-dir",
            str(tmp_path / "state"),
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd=ROOT,
    )
    assert proc.returncode == 0 and json.loads(proc.stdout)["ok"] is True
    help_proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from aitopsy.cli import main; sys.exit(main())",
            "--help",
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd=ROOT,
    )
    assert help_proc.returncode == 0 and "import-export" in help_proc.stdout


# -- Wave 5 CLI surface: budget / pilot / claim --out / release / show provenance -----------
def _json(state: Path, *argv: str) -> tuple[int, dict]:
    code, out, _ = _cli(*argv, "--json", "--state-dir", str(state))
    return code, json.loads(out)


def test_work_claim_out_writes_private_pack_and_release(tmp_path: Path, monkeypatch) -> None:
    import aitopsy.pipeline as pipeline

    lease = {
        "lease_id": "tok-1", "pack_id": "pk-1", "worker": "w", "fence": 1, "schema": "map.v1",
        "units": ["c1/0", "c1/1"], "messages": [{"role": "user", "content": "SECRET-PROMPT"}],
        "payload": {"units": ["big"]}, "egress_receipt": "rc-1", "prompt_version": "v1",
    }  # fmt: skip
    seen: dict = {}

    def fake_claim(conn, paths, config, *, worker_id, run_id=None):
        seen["run_id"] = run_id
        return lease

    monkeypatch.setattr(pipeline, "claim_work", fake_claim)
    out = tmp_path / "packs" / "pack.json"
    state = tmp_path / "state"
    code, payload = _json(state, "work", "claim", "--run", "run_x", "--out", str(out))
    data = payload["data"]
    assert code == 0 and seen["run_id"] == "run_x"
    assert "SECRET-PROMPT" not in json.dumps(payload) and "messages" not in data["lease"]
    assert data["lease"]["units"] == 2 and data["lease"]["out"] == str(out)
    assert json.loads(out.read_text())["messages"][0]["content"] == "SECRET-PROMPT"
    if sys.platform != "win32":
        assert out.stat().st_mode & 0o777 == 0o600
    code, payload = _json(state, "work", "release", "tok-unknown")
    assert code == 5 and payload["error"]["code"] == "lease_error"  # unknown token, any build
    monkeypatch.setattr(
        pipeline, "release_work",
        lambda conn, *, lease_id, reason: {"lease_id": lease_id, "reason": reason},
        raising=False,
    )  # fmt: skip
    code, payload = _json(state, "work", "release", "tok-1")
    assert code == 0 and payload["data"] == {"lease_id": "tok-1", "reason": "released by worker"}
    monkeypatch.delattr(pipeline, "release_work", raising=False)  # pre-5C fallback path
    code, payload = _json(state, "work", "release", "tok-unknown")
    assert code == 5 and payload["error"]["code"] == "lease_error"
    assert _json(state, "work", "release")[0] == 2


def test_plan_run_budget_and_run_pilot_contracts(tmp_path: Path, monkeypatch) -> None:
    import aitopsy.pipeline as pipeline

    state = tmp_path / "state"
    calls: list = []

    def old_plan(conn, paths, config, *, preset, roots, exclusions):
        calls.append((config.inference.max_tokens_per_run, roots))
        return {"plan_id": "p1"}

    monkeypatch.setattr(pipeline, "plan_run", old_plan)
    code, payload = _json(state, "plan-run", "--budget", "5000")
    assert code == 0 and calls == [(5000, None)] and payload["data"]["budget_tokens"] == 5000
    assert _json(state, "plan-run", "--budget", "0")[0] == 2

    def new_plan(conn, paths, config, *, preset, roots, exclusions, max_tokens_per_run=None):
        calls.append(("cap", max_tokens_per_run, config.inference.max_tokens_per_run))
        return {"plan_id": "p2"}

    monkeypatch.setattr(pipeline, "plan_run", new_plan)
    assert _json(state, "plan-run", "--budget", "7")[0] == 0 and calls[-1] == ("cap", 7, 0)

    def old_exec(conn, paths, config, *, plan_id, resume, backend):
        return {"run_id": "r"}

    monkeypatch.setattr(pipeline, "execute_run", old_exec)
    code, payload = _json(state, "run", "--pilot")
    assert code == 3 and payload["error"]["details"]["parameter"] == "pilot"
    assert _json(state, "run", "--pilot", "--resume")[0] == 2
    monkeypatch.setattr(
        pipeline, "execute_run",
        lambda conn, paths, config, *, plan_id, resume, backend, pilot=False: {"pilot": pilot},
    )  # fmt: skip
    code, payload = _json(state, "run", "--pilot")
    assert code == 0 and payload["data"]["pilot"] is True


def test_show_infers_compartment_and_blocks_explicit_conflicts(tmp_path: Path) -> None:
    from aitopsy.domain.evidence import SpanRef
    from aitopsy.evidence.projection import open_projection

    state = tmp_path / "state"
    proj = open_projection(state / "projection.sqlite")
    text = "use uv for everything"
    ref = SpanRef.from_text("cv", 0, 0, text, 0, 6).format()
    proj.execute(
        "INSERT INTO projection_turns (event_id, conv_id, turn_index, author_kind, span_ref, "
        "project_id, privacy_lane, source_revision, policy_version, text) VALUES "
        "('e0', 'cv', 0, 'human_typed', ?, 'proj-a', 'local_only', 'r', 'p', ?)",
        (ref, text),
    )
    proj.commit()
    proj.close()
    code, payload = _json(state, "show", ref)
    assert code == 0 and payload["data"]["text"] == "use uv"
    assert payload["data"]["project_id"] == "proj-a"
    assert payload["data"]["lane_source"] == "default"
    assert payload["data"]["project_source"] == "inferred"
    code, payload = _json(state, "show", ref, "--project", "proj-b")
    assert code == 6 and payload["error"]["details"]["rule"] == "projection.compartment_conflict"
    assert _json(state, "show", ref, "--lane", "cloud")[0] == 6
    assert _json(state, "show", ref, "--project", "proj-a", "--lane", "local_only")[0] == 0
