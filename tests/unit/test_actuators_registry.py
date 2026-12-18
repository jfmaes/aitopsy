"""Per-actuator compiler registry, CRLF-exact rule patches, hook id hardening, and
force-finishing a partially reverted apply (synthetic files only)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from aitopsy.actuators import apply_engine as engine
from aitopsy.actuators.compiler_registry import compile_proposal, compile_proposal_patch
from aitopsy.actuators.hook_compiler import HookGateError, HookSpec, compile_hook
from aitopsy.actuators.rules_patcher import RuleBlock, patch_rules, read_target_text
from aitopsy.actuators.skill_compiler import InsufficientSupportError
from aitopsy.domain.change import ApplyReceipt
from aitopsy.domain.evidence import SpanRef
from aitopsy.domain.utilization import ActuatorId, DetectorId, FrictionEvent, Proposal


def _proposal(det: DetectorId, act: ActuatorId, pid: str = "pr-test") -> Proposal:
    return Proposal(pid, det, act, f"{det}->{act}", "pred", "target", "guard", 0)


def _event(det: DetectorId, conv: str, turn: int = 0, **payload: object) -> FrictionEvent:
    text = f"evidence text {conv} {turn}"
    span = SpanRef.from_text(conv, turn, turn, text, 0, len(text))
    return FrictionEvent(f"fx-{conv}-{turn}", det, conv, 0.6, episode_id=f"ep-{conv}",
                         task_class="bugfix", span_ref=span, payload=dict(payload))  # fmt: skip


def _apply_ok(patch_set, root: Path) -> None:
    pv = engine.preview(patch_set, root=root)
    assert pv.ok, pv.conflicts


def test_rules_compile_preserves_crlf_and_stable_ids(tmp_path: Path) -> None:
    agents = tmp_path / "AGENTS.md"
    agents.write_bytes(b"# Rules\r\n\r\n- user line\r\n")
    events = [_event(DetectorId.D12, "c1", claim="Run tests before claiming done.")]
    ps = compile_proposal_patch(
        _proposal(DetectorId.D12, ActuatorId.A2), evidence=events, target_root=tmp_path
    )
    (patch,) = ps.patches
    assert patch.base_hash == hashlib.sha256(agents.read_bytes()).hexdigest()
    _apply_ok(ps, tmp_path)
    receipt = engine.apply(ps, tmp_path / ".bk", commit=True, root=tmp_path)
    assert isinstance(receipt, ApplyReceipt)
    data = agents.read_bytes()
    assert data.startswith(b"# Rules\r\n\r\n- user line\r\n") and b"\n" not in data.replace(
        b"\r\n", b""
    )
    again = compile_proposal_patch(
        _proposal(DetectorId.D12, ActuatorId.A2), evidence=events, target_root=tmp_path
    )
    assert again.patches == ()  # same intent -> same stable rule id -> no-op
    assert read_target_text(agents) == data.decode()


def test_patch_rules_handles_crlf_text_directly() -> None:
    old = "head\r\n"
    result = patch_rules("AGENTS.md", old, [RuleBlock("r1", ("one",))], proposal_id="p")
    (patch,) = result.compiled.patch_set.patches
    assert patch.base_hash == hashlib.sha256(old.encode()).hexdigest()


def test_skill_compile_enforces_episode_gate(tmp_path: Path) -> None:
    prop = _proposal(DetectorId.D2, ActuatorId.A4)
    two = [_event(DetectorId.D2, f"c{i}", prompt="run the release checklist") for i in range(2)]
    with pytest.raises(InsufficientSupportError):
        compile_proposal(prop, evidence=two, target_root=tmp_path)
    three = [*two, _event(DetectorId.D2, "c9", prompt="run the release checklist")]
    compiled = compile_proposal(prop, evidence=three, target_root=tmp_path)
    (patch,) = compiled.patch_set.patches
    assert patch.target == "skills/run-the-release-checklist/SKILL.md"
    _apply_ok(compiled.patch_set, tmp_path)


def test_config_actuators_compile_against_disk(tmp_path: Path) -> None:
    (tmp_path / ".claude").mkdir()
    (tmp_path / ".claude" / "settings.json").write_text('{"permissions": {"allow": []}}\n')
    cases = [
        (ActuatorId.A1, DetectorId.D1, {"family": "git status"}, ".claude/settings.json"),
        (ActuatorId.A6, DetectorId.D8, {}, ".claude/settings.json"),
        (ActuatorId.A7, DetectorId.D5, {}, ".claude/settings.json"),
        (ActuatorId.A8, DetectorId.D3, {"path": "src/core/app.py"}, "AGENTS.md"),
        (ActuatorId.A9, DetectorId.D6, {}, "AGENTS.md"),
        (ActuatorId.A10, DetectorId.D14, {"claim": "State the output format."}, "HABITS.md"),
    ]
    for act, det, payload, target in cases:
        ps = compile_proposal_patch(
            _proposal(det, act, f"pr-{act}"), evidence=[_event(det, "c1", **payload)],
            target_root=tmp_path,
        )  # fmt: skip
        assert [p.target for p in ps.patches] == [target], act
        _apply_ok(ps, tmp_path)
    allow = compile_proposal_patch(
        _proposal(DetectorId.D1, ActuatorId.A1),
        evidence=[_event(DetectorId.D1, "c1", family="ls")],
        target_root=tmp_path,
    )
    assert "Bash(ls:*)" in allow.patches[0].unified_diff
    with pytest.raises(Exception, match="no command family"):
        compile_proposal(_proposal(DetectorId.D1, ActuatorId.A1), target_root=tmp_path)


def test_hook_compile_from_d12_evidence_and_rule_id_injection(tmp_path: Path) -> None:
    events = [
        _event(DetectorId.D12, conv, turn, rule_id="no-force-push", pattern=r"git push (-f|--)")
        for conv, turn in (("s1", 1), ("s1", 4), ("s2", 2))
    ]
    prop = _proposal(DetectorId.D12, ActuatorId.A5)
    with pytest.raises(Exception, match="block examples"):
        compile_proposal(prop, evidence=events, target_root=tmp_path)
    compiled = compile_proposal(
        prop, evidence=events, target_root=tmp_path, spec={"block_examples": ["git push --force"]}
    )
    assert {p.target for p in compiled.patch_set.patches} == {
        "hooks/aitopsy_no_force_push.py", "hooks/test_aitopsy_no_force_push.py",
    }  # fmt: skip
    evil = HookSpec(
        hook_id="safe_id", rule_id='x"""\nimport os\n"""', event="pre_tool", pattern="bad",
        message="m", allow_examples=("ok",), block_examples=("bad",),
    )  # fmt: skip
    with pytest.raises(HookGateError):
        compile_hook(evil, proposal_id="p", coverage="COVERED_BUT_VIOLATED", violations=3,
                     sessions=2)  # fmt: skip


def test_revert_force_finishes_partial_revert(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    (root / "a.md").write_bytes(b"a\n")
    (root / "b.md").write_bytes(b"b\n")
    from aitopsy.actuators.diffing import build_patch_set, file_patch

    ps = build_patch_set("p", (file_patch("a.md", "a\n", "A\n"), file_patch("b.md", "b\n", "B\n")))
    receipt = engine.apply(ps, tmp_path / "bk", commit=True, root=root)
    assert isinstance(receipt, ApplyReceipt)
    (root / "b.md").write_text("user edit\n")
    partial = engine.revert(receipt, tmp_path / "bk", root=root)
    assert partial.skipped_user_edited == ("b.md",) and (root / "a.md").read_text() == "a\n"
    manifest = json.loads((tmp_path / "bk" / receipt.journal_id / "manifest.json").read_text())
    assert manifest["status"] == "partially_reverted"
    with pytest.raises(engine.RevertError, match="force"):
        engine.revert(receipt, tmp_path / "bk", root=root)
    done = engine.revert(receipt, tmp_path / "bk", root=root, force=True)
    assert set(done.restored) == {"a.md", "b.md"} and (root / "b.md").read_text() == "b\n"
