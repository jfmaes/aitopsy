"""Actuator compilers (A1-A10) and the transactional apply/revert engine (synthetic files)."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from aitopsy.actuators import apply_engine as engine
from aitopsy.actuators import config_patcher as cfgp
from aitopsy.actuators.diffing import apply_diff, build_patch_set, file_patch, make_diff
from aitopsy.actuators.hook_compiler import (
    CoverageStatus,
    HookGateError,
    HookSpec,
    compile_hook,
    coverage_from_events,
)
from aitopsy.actuators.rules_patcher import RuleBlock, patch_rules
from aitopsy.actuators.skill_compiler import (
    InsufficientSupportError,
    SkillExample,
    SkillSpec,
    compile_skill,
)
from aitopsy.domain.change import ApplyReceipt, PatchOp, PatchSet
from aitopsy.domain.evidence import SpanRef, hash8
from aitopsy.domain.utilization import ActuatorId, DetectorId, FrictionEvent
from aitopsy.errors import UsageError


def _snapshot(root: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()
    }


# -- diffing --------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("a\nb\nc\n", "a\nB\nc\nd\n"),
        ("x\ny", "x\ny\nz"),
        ("x\ny\n", "x\ny"),
        ("", "first line\n"),
        ("one\n" * 30, "one\n" * 10 + "two\n" + "one\n" * 20),
        ("crlf\r\nline\r\n", "crlf\r\nchanged\r\n"),
        ("keep\u2028sep\n", "keep\u2028sep\nmore\n"),
    ],
)
def test_unified_diff_round_trips_exactly(old: str, new: str) -> None:
    assert apply_diff(old, make_diff(old, new, "f.txt")) == new


# -- rules patcher (A1/A2 scope, 150-line budget) ---------------------------------------
def _rule(rule_id: str, n: int, priority: float = 0.0) -> RuleBlock:
    return RuleBlock(rule_id, tuple(f"{rule_id} line {i}" for i in range(n)), priority)


def test_rules_patch_enforces_line_budget_and_displacement() -> None:
    user = "# Project\n\nUser prose stays untouched.\n"
    seeded = patch_rules(
        "AGENTS.md", user, [_rule("old-dead", 30), _rule("old-live", 20)], proposal_id="p0"
    )
    current = apply_diff(user, seeded.compiled.patch_set.patches[0].unified_diff)
    new_rules = [_rule(f"r{i}", 25, priority=float(i)) for i in range(5)]
    result = patch_rules("AGENTS.md", current, new_rules, proposal_id="p1", usage={"old-live": 4})
    assert result.managed_lines <= 150 and result.trimmed
    assert result.added[0] == "r4"  # highest priority admitted first
    assert [d.rule_id for d in result.displacement] == ["old-dead"]
    patch = result.compiled.patch_set.patches[0]
    plus = [
        ln
        for ln in patch.unified_diff.splitlines()
        if ln.startswith("+") and not ln.startswith("+++")
    ]
    assert len(plus) <= 150
    after = apply_diff(current, patch.unified_diff)
    assert after.startswith(user) and "<!-- aitopsy:begin repo-rules -->" in after
    displaced = patch_rules(
        "AGENTS.md", current, new_rules, proposal_id="p2", usage={"old-live": 4}, displace_dead=True
    )
    assert "old-dead" in displaced.retired and len(displaced.added) > len(result.added)
    with pytest.raises(UsageError):
        patch_rules("CLAUDE.md", "", [], proposal_id="p3", scope="global", max_lines=151)


# -- skill compiler (A4) ----------------------------------------------------------------
def _example(ep: str) -> SkillExample:
    text = f"episode {ep} resolved by pinning the lockfile"
    return SkillExample(
        ep, SpanRef.from_text(f"c-{ep}", 3, 3, text, 0, len(text)), "lock drift", "uv lock"
    )


def _spec(*episodes: str, verification: tuple[str, ...] = ("uv run pytest -q",)) -> SkillSpec:
    return SkillSpec(
        name="lockfile-drift-recovery",
        description="Recover from dependency lockfile drift.",
        triggers=("lockfile out of date", "resolution failed"),
        steps=("Run `uv lock`.", "Re-run the failing command."),
        verification=verification,
        examples=tuple(_example(e) for e in episodes),
    )


def test_skill_compiler_requires_three_distinct_episodes() -> None:
    with pytest.raises(InsufficientSupportError):
        compile_skill(_spec("e1", "e2"), proposal_id="p")
    with pytest.raises(InsufficientSupportError):
        compile_skill(_spec("e1", "e1", "e2"), proposal_id="p")
    with pytest.raises(UsageError):
        compile_skill(_spec("e1", "e2", "e3", verification=()), proposal_id="p")
    skill = compile_skill(_spec("e3", "e1", "e2"), proposal_id="p")
    assert skill.support == 3 and skill.path == "skills/lockfile-drift-recovery/SKILL.md"
    assert (
        "## Verification gate (mandatory)" in skill.text
        and "- [ ] `uv run pytest -q`" in skill.text
    )
    assert "## When to use" in skill.text and skill.text.count("- Evidence: `c-e") == 3
    assert skill.text == compile_skill(_spec("e1", "e2", "e3"), proposal_id="p").text
    assert skill.compiled.actuator is ActuatorId.A4
    assert skill.compiled.patch_set.patches[0].op is PatchOp.CREATE


# -- hook compiler (A5) -----------------------------------------------------------------
HOOK = HookSpec(
    hook_id="no_force_push",
    rule_id="no-force-push",
    event="pre_tool",
    pattern=r"git push (-f|--force)\b",
    message="Force pushes are forbidden by project rule no-force-push.",
    allow_examples=("git push origin main", "git status"),
    block_examples=("git push --force origin main", "git push -f origin dev"),
)


def _d12(conv: str, turn: int) -> FrictionEvent:
    text = "git push --force origin main"
    span = SpanRef(conv, turn, turn, 0, len(text), hash8(text))
    return FrictionEvent(
        f"fx-{conv}{turn}",
        DetectorId.D12,
        conv,
        0.8,
        span_ref=span,
        payload={"rule_id": "no-force-push"},
    )


def test_hook_compiler_gates_on_covered_but_violated() -> None:
    status, violations, sessions = coverage_from_events(
        [_d12("s1", 1), _d12("s1", 4), _d12("s2", 2)], "no-force-push"
    )
    assert status == CoverageStatus.COVERED_BUT_VIOLATED and (violations, sessions) == (3, 2)
    with pytest.raises(HookGateError):
        compile_hook(
            HOOK, proposal_id="p", coverage="COVERED_AND_FOLLOWED", violations=5, sessions=3
        )
    with pytest.raises(HookGateError):
        compile_hook(HOOK, proposal_id="p", coverage=status, violations=2, sessions=2)
    bad = HookSpec(
        **{**{f: getattr(HOOK, f) for f in HOOK.__slots__}, "allow_examples": ("git push -f x",)}
    )
    with pytest.raises(HookGateError):
        compile_hook(bad, proposal_id="p", coverage=status, violations=3, sessions=2)


def test_hook_compiler_emits_runnable_hook_and_passing_paired_test(tmp_path: Path) -> None:
    hook = compile_hook(
        HOOK, proposal_id="p-hook", coverage="COVERED_BUT_VIOLATED", violations=3, sessions=2
    )
    receipt = engine.apply(hook.compiled.patch_set, tmp_path / "bk", commit=True, root=tmp_path)
    assert isinstance(receipt, ApplyReceipt)
    script = tmp_path / hook.script_path

    def run(command: str) -> subprocess.CompletedProcess[str]:
        payload = json.dumps({"tool_input": {"command": command}})
        return subprocess.run(
            [sys.executable, str(script)],
            input=payload,
            capture_output=True,
            text=True,
            check=False,
        )

    blocked = run("git push --force origin main")
    assert blocked.returncode == 2 and "[aitopsy:no_force_push]" in blocked.stderr
    assert run("git push origin main").returncode == 0
    paired = subprocess.run(
        [sys.executable, str(tmp_path / hook.test_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert paired.returncode == 0, paired.stderr
    assert "Ran 2 tests" in paired.stderr and "OK" in paired.stderr


# -- config patcher (A1, A6-A10) --------------------------------------------------------
def test_config_patches_preserve_user_entries() -> None:
    settings = (
        json.dumps({"permissions": {"allow": ["Bash(make:*)"]}, "theme": "dark"}, indent=2) + "\n"
    )
    allow = cfgp.permission_allowlist_patch(
        "settings.json", settings, ["git status", "ls", "ls"], proposal_id="p"
    )
    assert allow.actuator is ActuatorId.A1
    merged = json.loads(apply_diff(settings, allow.patch_set.patches[0].unified_diff))
    assert merged["permissions"]["allow"] == ["Bash(make:*)", "Bash(git status:*)", "Bash(ls:*)"]
    assert merged["theme"] == "dark"
    noop = cfgp.permission_allowlist_patch("settings.json", settings, ["make"], proposal_id="p")
    assert noop.patch_set.patches == ()
    with pytest.raises(UsageError):
        cfgp.json_set_patch(
            "s.json", "{not json", ("a",), 1, proposal_id="p", actuator=ActuatorId.A6
        )
    mcp = json.dumps({"mcpServers": {"unused": {"command": "srv"}}})
    hygiene = cfgp.context_hygiene_patch(
        "m.json", mcp, proposal_id="p", split_after_turns=80, disable_mcp_servers=["unused"]
    )
    data = json.loads(apply_diff(mcp, hygiene.patch_set.patches[0].unified_diff))
    assert data["mcpServers"]["unused"]["disabled"] is True and hygiene.actuator is ActuatorId.A7
    text = None
    for card in ("c1", "c2", "c3"):
        patch = cfgp.habit_card_patch("HABITS.md", text, card, f"habit {card}", proposal_id="p")
        text = apply_diff(text or "", patch.patch_set.patches[0].unified_diff)
    assert (
        "[c1]" not in text
        and "[c2]" in text
        and "[c3]" in text
        and "retired card c1" in patch.notes
    )
    gate = cfgp.workflow_gate_patch(
        "AGENTS.md", "# Repo\n", "refactor", ["Write a plan."], proposal_id="p"
    )
    assert gate.actuator is ActuatorId.A9 and gate.patch_set.context_token_delta > 0
    assert (
        cfgp.memory_map_patch(
            "AGENTS.md", None, [("src/app.py", "entry")], proposal_id="p"
        ).actuator
        is ActuatorId.A8
    )
    assert (
        cfgp.routing_defaults_patch(
            "r.json", None, {"trivial_qa": {"model": "small"}}, proposal_id="p"
        ).actuator
        is ActuatorId.A6
    )


# -- apply engine -----------------------------------------------------------------------
@pytest.fixture()
def tree(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "docs").mkdir(parents=True)
    (root / "AGENTS.md").write_bytes(b"# Agents\nrule one\n")
    (root / "docs" / "old.md").write_bytes(b"obsolete\n")
    return root


def _patch_set(root: Path) -> PatchSet:
    agents = (root / "AGENTS.md").read_text()
    return build_patch_set(
        "prop-1",
        (
            file_patch("AGENTS.md", agents, agents + "rule two\n"),
            file_patch("new/HOOK.md", None, "hook\n"),
            file_patch("docs/old.md", "obsolete\n", None),
        ),
    )


def test_dry_run_preview_never_writes(tree: Path) -> None:
    before = _snapshot(tree)
    result = engine.apply(_patch_set(tree), tree / ".aitopsy" / "backups", root=tree)
    assert isinstance(result, engine.PreviewResult) and result.ok
    assert "+rule two" in result.diff and _snapshot(tree) == before
    assert not (tree / ".aitopsy").exists()


def test_commit_backs_up_and_revert_restores_exact_bytes(tree: Path) -> None:
    before = _snapshot(tree)
    backups = engine.default_backup_root(tree)
    receipt = engine.apply(_patch_set(tree), backups, commit=True, root=tree)
    assert isinstance(receipt, ApplyReceipt) and receipt.clean
    assert (tree / "AGENTS.md").read_text().endswith("rule two\n")
    assert (tree / "new" / "HOOK.md").exists() and not (tree / "docs" / "old.md").exists()
    for rec in receipt.backups:
        if rec.existed:
            blob = (
                backups / receipt.journal_id / "objects" / str(rec.backup_object_hash)
            ).read_bytes()
            assert hashlib.sha256(blob).hexdigest() == rec.backup_object_hash
    manifest = json.loads((backups / receipt.journal_id / "manifest.json").read_text())
    assert manifest["status"] == "applied"
    reverted = engine.revert(receipt, backups, root=tree)
    assert set(reverted.restored) == {"AGENTS.md", "new/HOOK.md", "docs/old.md"}
    assert {k: v for k, v in _snapshot(tree).items() if not k.startswith(".aitopsy")} == before
    with pytest.raises(engine.RevertError):
        engine.revert(receipt.journal_id, backups, root=tree)


def test_conflict_detection_on_modified_target(tree: Path) -> None:
    patch_set = _patch_set(tree)
    (tree / "AGENTS.md").write_bytes(b"# Agents\nuser edited\n")
    before = _snapshot(tree)
    pv = engine.preview(patch_set, root=tree)
    assert not pv.ok and any("changed since proposal" in c for c in pv.conflicts)
    with pytest.raises(engine.PatchConflictError):
        engine.apply(patch_set, tree / ".aitopsy" / "backups", commit=True, root=tree)
    assert _snapshot(tree) == before


def test_revert_skips_user_edited_target(tree: Path) -> None:
    backups = engine.default_backup_root(tree)
    receipt = engine.apply(_patch_set(tree), backups, commit=True, root=tree)
    assert isinstance(receipt, ApplyReceipt)
    (tree / "AGENTS.md").write_bytes(b"post-apply user edit\n")
    reverted = engine.revert(receipt, backups, root=tree)
    assert reverted.skipped_user_edited == ("AGENTS.md",)
    assert (tree / "AGENTS.md").read_bytes() == b"post-apply user edit\n"


def test_mid_apply_crash_rolls_back(tree: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    before = _snapshot(tree)
    real = engine._atomic_write
    calls = {"n": 0}

    def flaky(path: Path, data: bytes) -> None:
        if path.name == "HOOK.md":
            calls["n"] += 1
            raise OSError("simulated crash")
        real(path, data)

    monkeypatch.setattr(engine, "_atomic_write", flaky)
    with pytest.raises(OSError, match="simulated crash"):
        engine.apply(_patch_set(tree), tree / ".aitopsy" / "backups", commit=True, root=tree)
    assert calls["n"] == 1
    assert {k: v for k, v in _snapshot(tree).items() if not k.startswith(".aitopsy")} == before
    manifest = next((tree / ".aitopsy" / "backups").glob("*/manifest.json"))
    assert json.loads(manifest.read_text())["status"] == "rolled_back"


def test_path_traversal_is_rejected(tree: Path) -> None:
    escape = build_patch_set("p", (file_patch("../outside.md", None, "x\n"),))
    with pytest.raises(UsageError):
        engine.preview(escape, root=tree)
