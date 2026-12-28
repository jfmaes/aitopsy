"""Metadata-only workspace changes must affect identity, lane checks and cursor reuse."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from aitopsy import transcripts as tr
from aitopsy.config import AitopsyConfig
from aitopsy.discovery.roots import PathFilter
from aitopsy.domain.source import NativeChatRef
from aitopsy.evidence import RawConversation, normalize_batch
from aitopsy.evidence.provenance import infer_project, project_key_for_path
from aitopsy.pipeline.ingest_helpers import raw_conversation
from aitopsy.policy.restricted import matcher_for
from aitopsy.sources import registry
from aitopsy.sources._base import digest_records


def _chat(*metadata: dict, hint: str | None = None, source: str = "codex") -> tuple[
    RawConversation, str
]:
    cand = SimpleNamespace(adapter_id=source, store_id="st")
    ref = NativeChatRef("st", "snap", "n1", "loc", project_hint=hint)
    records = [
        {"role": "user", "text": "Explain /example/mentioned.", "locator": f"L{i}", "meta": m}
        for i, m in enumerate(metadata)
    ]
    raw, _ = raw_conversation("c1", "snap", cand, ref, records, AitopsyConfig(), 0, {})
    return raw, digest_records(records, ref)


def _lane(raw: RawConversation, *exclude: str) -> tuple[str | None, str]:
    item, = tr._convs_of_batch(
        normalize_batch([raw]), [raw], raw.store_kind, matcher_for(),
        PathFilter(exclude=exclude), [], {}, {},
    )
    return tr.place(item, tr.HideRules(), "hidden", unknown_workspace="skip")


@pytest.mark.parametrize("key", ["workspace", "workspace_root", "project_root", "project_hint"])
def test_native_workspace_aliases_control_placement_and_digest(tmp_path: Path, key: str) -> None:
    ws = tmp_path / "example folder"
    ws.mkdir()

    def at(path: Path) -> tuple[RawConversation, str]:
        if key == "project_hint":
            return _chat({}, hint=path.as_uri())
        return _chat({key: path.as_uri()}, hint="opaque-project-id")

    raw, digest = at(ws)
    assert at(tmp_path / "other")[1] != digest
    assert infer_project(raw) == project_key_for_path(str(ws))
    assert _lane(raw) == (tr.OPEN, "")
    (ws / ".aitopsy-private").touch()
    assert _lane(raw) == (tr.HIDDEN, tr.H_MARKER)


def test_real_cwd_wins_but_every_workspace_remains_subject_to_exclusions(tmp_path: Path) -> None:
    cwd, alias, hint = (str(tmp_path / name) for name in ("app", "alias", "hint"))
    raw, _ = _chat({"workspace_root": alias}, {"cwd": cwd}, hint=hint)
    assert infer_project(raw) == project_key_for_path(cwd)
    assert tr._workspaces([raw])[0] == cwd
    for path in (cwd, alias, hint):
        assert _lane(raw, path) == (tr.HIDDEN, tr.H_ISOLATED)


def test_workspace_only_records_do_not_disappear_or_create_messages(tmp_path: Path) -> None:
    start, end = str(tmp_path / "start"), str(tmp_path / "end")
    cand = SimpleNamespace(adapter_id="codex", store_id="st")
    ref = NativeChatRef("st", "snap", "n1", "loc", project_hint="opaque-id")
    records = [
        {"role": "system", "text": "", "locator": "L0", "meta": {"workspace": start}},
        {"role": "user", "text": "Check the build.", "locator": "L1"},
        {"role": "system", "text": "", "locator": "L2", "meta": {"project_root": end}},
    ]
    raw, _ = raw_conversation("c1", "snap", cand, ref, records, AitopsyConfig(), 0, {})
    assert len(raw.turns) == 1
    assert infer_project(raw) == project_key_for_path(start)
    assert _lane(raw, end) == (tr.HIDDEN, tr.H_ISOLATED)


@pytest.mark.parametrize("source", ["generic_export", "test_plugin"])
def test_untrusted_sources_cannot_claim_paths(monkeypatch: pytest.MonkeyPatch, source: str) -> None:
    monkeypatch.setitem(registry._ORIGINS, "test_plugin", "synthetic")
    raw, _ = _chat({"cwd": "/example/app", "project_root": "/example/other"},
                   source=source, hint="/example/hint")
    assert infer_project(raw) is None
    assert tr._workspaces([raw]) == []


def test_opaque_ids_relative_paths_and_prose_cannot_establish_workspace() -> None:
    raw, _ = _chat({"workspace": "not-a-path", "workspace_root": "relative/tree",
                    "project_root": "file://example/remote"}, hint="opaque-id")
    assert tr._workspaces([raw]) == []
    assert _lane(raw) == (None, tr.R_UNKNOWN)
