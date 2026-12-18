"""Useful, grounded skills through the real CLI (generated sessions, pull worker, no commit).

Repeated workflows consolidate into one skill whose gate lists the check the sessions
actually ran and passed; a single occurrence, an agent echo, a fork's copied prefix, a
personal statement and a failed final check never manufacture a skill or a rule. Every
preview runs against an isolated temporary ``--root`` and writes nothing.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from proposal_fixtures import (
    CHECK,
    WORKFLOW,
    Cli,
    full_run,
    isolate,
    make_cli,
    quoting,
    tree,
    workflow_turns,
    write_claude,
)

SKILL_FILE = re.compile(r"\+\+\+ b/(\S*SKILL\.md)")


def _seed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, n: int, **kw: object
          ) -> tuple[Cli, Path, Path]:
    root = isolate(monkeypatch, tmp_path)
    cli = make_cli(root)
    home, repo = root / "logs", root / "catalog"
    for i in range(n):
        write_claude(home, f"wf-{i}", repo, workflow_turns(i, **kw), day=i + 1)  # type: ignore[arg-type]
    return cli, home, repo


def _skill_previews(cli: Cli, target: Path) -> list[tuple[dict, str]]:
    out = []
    for prop in cli("proposals", "list", "--ranked", "--limit", "50")["proposals"]:
        preview = cli("apply", "--proposal", prop["proposal_id"], "--root", str(target),
                      "--preview")
        if SKILL_FILE.search(preview["diff"]):
            out.append((prop, preview["diff"]))
    return out


def _gate(diff: str) -> str:
    return diff.split("## Verification gate")[-1].split("## Examples")[0]


def test_repeated_workflow_is_one_grounded_skill_with_its_observed_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli, home, repo = _seed(tmp_path, monkeypatch, 3)
    full_run(cli, home)
    target = tmp_path / "preview-root"
    target.mkdir()
    before = {"target": tree(target), "repo": tree(repo), "home": tree(tmp_path / "home")}
    previews = _skill_previews(cli, target)
    assert len(previews) == 1  # macro, anchor cluster, Map cluster and D16 hint consolidated
    prop, diff = previews[0]
    gate = _gate(diff)
    assert f"`{CHECK}`" in gate and "expected:" in gate and "observed passing in 3" in gate
    assert "evidence `" in gate and "never runs them" in gate
    result_ref = re.search(r"evidence `([^`]+)`", gate)
    assert result_ref is not None
    proof = cli("show", result_ref[1], "--lane", "local_only")
    assert proof["verified"] and "passed" in proof["text"]
    assert "Run the project's test and lint commands" not in diff  # no runnable boilerplate
    assert "src/catalog.py" in diff.split("## Procedure")[-1].split("## Verification")[0]
    front = diff.split("+---")[1]
    description = next(line for line in front.splitlines() if line.startswith("+description:"))
    assert json.loads(description.split(":", 1)[1].strip()) == WORKFLOW  # parseable YAML scalar
    # The preview wrote nothing anywhere: not the preview root, the repo or the home.
    assert {"target": tree(target), "repo": tree(repo), "home": tree(tmp_path / "home")} == before
    # Idempotent: recomputing proposals keeps exactly one OPEN skill with the same id.
    cli("report", "--tier0")
    again = _skill_previews(cli, target)
    assert [p["proposal_id"] for p, _ in again] == [prop["proposal_id"]]


def test_single_occurrence_is_a_lead_not_a_skill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli, home, _repo = _seed(tmp_path, monkeypatch, 1)
    full_run(cli, home)
    assert _skill_previews(cli, tmp_path / "cwd") == []


def test_failed_final_check_never_appears_as_a_passing_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli, home, _repo = _seed(tmp_path, monkeypatch, 3, final="fail")
    full_run(cli, home)
    target = tmp_path / "preview-root"
    target.mkdir()
    previews = _skill_previews(cli, target)
    assert len(previews) == 1
    gate = _gate(previews[0][1])
    assert CHECK not in gate and "No verification command was observed" in gate
    assert "- [ ]" not in gate  # no checkbox pretends an unobserved check is runnable


def test_agent_echo_is_not_independent_support(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = isolate(monkeypatch, tmp_path)
    cli = make_cli(root)
    home, repo = root / "logs", root / "catalog"
    write_claude(home, "typed", repo, workflow_turns(0), day=1)
    for i in (1, 2):  # the assistant, not the user, states the workflow
        turns = [("user", f"Please look at catalog issue {i} today."),
                 ("assistant", WORKFLOW), *workflow_turns(i)[1:]]
        write_claude(home, f"echo-{i}", repo, turns, day=i + 1)

    def mapper(unit: dict) -> list[dict]:
        typed = next(r["text"] for r in unit["turns"] if r["turn"] == unit["turn_start"])
        # The validators already refuse an assistant-sourced *directive*; an echo can still
        # arrive as a plain note, which must not become support for a skill either.
        return quoting(WORKFLOW, "workflow" if typed == WORKFLOW else "knowledge_doc")(unit)

    full_run(cli, home, mapper)
    assert len(cli.query("SELECT 1 FROM candidates WHERE claim = ?", (WORKFLOW,))) == 3
    assert _skill_previews(cli, tmp_path / "cwd") == []


def test_fork_copied_prefix_counts_once_but_genuine_repeats_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = isolate(monkeypatch, tmp_path)
    cli = make_cli(root, mode="none")
    home, repo = root / "logs", root / "catalog"
    base = workflow_turns(0)
    uuids = [f"owner-{j}" for j in range(len(base))]
    stamps = [f"2026-03-01T12:{j:02d}:00Z" for j in range(len(base))]
    write_claude(home, "owner", repo, base, day=1, uuids=uuids, stamps=stamps)
    for k in (1, 2):  # true forks: the copied prefix keeps the owner's ids and times
        turns = [*base[:3], ("assistant", f"Taking branch {k} of the investigation instead."),
                 ("user", f"Branch {k}: also review the importer for issue {k}.")]
        write_claude(home, f"fork-{k}", repo, turns, day=1,
                     uuids=[*uuids[:3], f"fork-{k}-3", f"fork-{k}-4"],
                     stamps=[*stamps[:3], f"2026-03-0{k + 1}T09:00:00Z",
                             f"2026-03-0{k + 1}T09:01:00Z"])
    cli("plan-run", "--root", str(home))
    cli("report", "--tier0")
    forks = {r["conv_id"]: json.loads(r["metadata_json"]).get("lineage") for r in cli.query(
        "SELECT conv_id, metadata_json FROM conversations")}
    assert sum(1 for v in forks.values() if v) == 2  # G's lineage marked both forks
    d2 = cli.query("SELECT DISTINCT conv_id FROM friction_events WHERE detector_id = 'D2'")
    assert d2 == []  # one independent occurrence: no macro, no cluster, no skill
    assert _skill_previews(cli, tmp_path / "cwd") == []
    # Control: three genuine repeats (other ids and times) are three occurrences.
    other = tmp_path / "control"
    other.mkdir()
    monkeypatch.chdir(other)
    cli2 = make_cli(other, mode="none")
    for i in range(3):
        write_claude(other / "logs", f"rep-{i}", other / "catalog", workflow_turns(i),
                     day=i + 1)
    cli2("plan-run", "--root", str(other / "logs"))
    cli2("report", "--tier0")
    assert len(cli2.query("SELECT DISTINCT conv_id FROM friction_events "
                          "WHERE detector_id = 'D2'")) == 3
    assert len(_skill_previews(cli2, other / "cwd-preview")) == 1


def test_personal_statement_is_never_a_rule_but_a_user_preference_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = isolate(monkeypatch, tmp_path)
    cli = make_cli(root, worker_lane="private")  # a private worker may read the biography
    home, repo = root / "logs", root / "catalog"
    bio = "I worked at SpringVista as an editor before moving into publishing."
    pref = "Always use uv run pytest instead of bare pytest in this repository."
    write_claude(home, "bio", repo, [("user", bio), ("assistant", "Noted.")], day=1)
    write_claude(home, "pref", repo, [("user", pref), ("assistant", "Understood.")], day=2)
    echo = "Always format Python files with ruff format before every commit."
    write_claude(home, "echo", repo, [
        ("user", "What did we settle on for the formatter?"), ("assistant", echo)], day=3)

    def mapper(unit: dict) -> list[dict]:
        found = []
        for sentence, bucket in ((bio, "personal"), (pref, "general_dev")):
            found += quoting(sentence, "preference", bucket=bucket, anchors=("pytest",))(unit)
        return found + quoting(echo, "knowledge_doc", anchors=("ruff",))(unit)

    full_run(cli, home, mapper)
    target = tmp_path / "preview-root"
    target.mkdir()
    diffs = [cli("apply", "--proposal", p["proposal_id"], "--root", str(target),
                 "--preview")["diff"]
             for p in cli("proposals", "list", "--limit", "50")["proposals"]]
    joined = "\n".join(diffs)
    assert "SpringVista" not in joined  # identity claims never become instructions
    assert "ruff format" not in joined  # an assistant statement is not the user's rule
    assert "uv run pytest instead of bare pytest" in joined  # the typed preference stays
    assert not list(target.iterdir())
    report = cli("report", "--full")
    channels = [report["proposals"], report["reuse_and_skills"],
                [p["top_proposals"] for p in report["projects"].values()]]
    assert "SpringVista" not in json.dumps(channels)  # no proposal channel carries it
    html = Path(report["files"]["html"]).read_text(encoding="utf-8")
    top = html.split("<h2>Top proposals</h2>")[1].split("</ul>")[0]
    assert "SpringVista" not in top


@pytest.mark.parametrize("same_origin", [False, True], ids=["unrelated", "clone"])
def test_same_named_repositories_only_pool_when_they_are_one_repository(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, same_origin: bool
) -> None:
    root = isolate(monkeypatch, tmp_path)
    cli = make_cli(root, mode="none")
    first, second = root / "work" / "catalog", root / "other" / "catalog"
    for repo, url in ((first, "https://example.invalid/team/catalog.git"),
                      (second, "https://example.invalid/team/catalog.git" if same_origin
                       else "https://example.invalid/other/catalog.git")):
        (repo / ".git").mkdir(parents=True)
        (repo / ".git" / "config").write_text(f'[remote "origin"]\n\turl = {url}\n',
                                               encoding="utf-8")
    for i, repo in enumerate((first, first, second)):
        write_claude(root / "logs", f"wf-{i}", repo, workflow_turns(i), day=i + 1)
    cli("plan-run", "--root", str(root / "logs"))
    cli("report", "--tier0")
    skills = _skill_previews(cli, root / "cwd")
    # Two sessions in one repo plus one in an unrelated namesake are no three-session
    # workflow; the same repository cloned twice is.
    assert len(skills) == (1 if same_origin else 0)
