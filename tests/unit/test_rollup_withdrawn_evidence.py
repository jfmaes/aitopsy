"""Memory map citations must open to an unwithdrawn passage, including in an older pin."""

from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_support_pipeline import (
    PROJECT,
    _artifact,
    _cfg,
    _episode,
    _rollup,
    _seed,
    _sub_ref,
    env,  # noqa: F401
)
from test_withdrawn_passage_readers import CLEAN, MESSAGE, NEIGHBOUR, REPLY, SECRET, _chat

from aitopsy.board.connection import connect
from aitopsy.board.suppressions import SuppressionIndex, record_target
from aitopsy.evidence.projection_identity import text_digest
from aitopsy.pipeline.gist_rollup import episode_support
from aitopsy.pipeline.verify_quality import check_i16


@pytest.mark.parametrize("edit", [False, True])
@pytest.mark.parametrize("target", ["artifact", "decision"])
def test_a_map_uses_only_openable_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, edit: bool, target: str,
) -> None:
    turns = [("user", MESSAGE), ("assistant", REPLY), ("user", NEIGHBOUR), ("user", MESSAGE)]
    chat = _chat(tmp_path, monkeypatch, turns)

    def windows() -> set[tuple[int, str]]:
        visible: set[tuple[int, str]] = set()
        with (closing(connect(chat.cli.board, readonly=True)) as board,
              closing(connect(chat.cli.state / "projection.sqlite", readonly=True)) as proj):
            held = SuppressionIndex.load(board)
            for pos, text in [(i, s) for i in (0, 3) for s in (SECRET, CLEAN, MESSAGE)] + [
                (2, NEIGHBOUR)
            ]:
                row = board.execute(
                    "SELECT ? AS conv_id, ? AS run_id, ? AS turn_start, ? AS turn_end, "
                    "? AS gist, '' AS intent, 'unknown' AS outcome, 'work' AS task_class",
                    (chat.chat, chat.run, pos, pos, text),
                ).fetchone()
                hit = episode_support(board, proj, row, chat.key, held)
                if hit:
                    assert hit[0].text == text
                    visible.add((pos, text))
        return visible

    assert len(windows()) == 7
    if edit:
        # The older run proves the first message and the repeat were identical.
        chat.replan([("user", MESSAGE + " New context for the original."), *turns[1:]])
    chat.suppress(target)
    assert windows() == {(0, CLEAN), (3, CLEAN), (2, NEIGHBOUR)}
    for pos in (0, 3):
        assert chat.frozen(chat.ref(pos)) is None
        assert chat.frozen(chat.ref(pos, len(SECRET) + 1)) == CLEAN


@pytest.mark.parametrize("more", [False, True])
def test_withdrawn_bullet_does_not_count_toward_a_required_overview(
    env: SimpleNamespace, more: bool,  # noqa: F811
) -> None:
    """If enough independent episodes remain, retain them in a deliverable map."""
    messages = {"c-held": MESSAGE, "c-next": NEIGHBOUR}
    if more:
        messages["c-keep"] = CLEAN
    refs = _seed(env, {conv: [("human_typed", text)] for conv, text in messages.items()})
    for conv, text in messages.items():
        env.conn.execute("UPDATE events SET text_hash=? WHERE conv_id=?", (text_digest(text), conv))
        _episode(env, conv, text, outcome="unknown")
    withdrawn = _sub_ref(refs["c-held", 0], MESSAGE, SECRET)
    _artifact(env, "ar_previous", SECRET, [withdrawn], tier="chat_extract")
    env.conn.execute("UPDATE artifacts SET status='RETRACTED' WHERE artifact_id='ar_previous'")
    body = env.conn.execute(
        "SELECT body_hash FROM artifacts WHERE artifact_id='ar_previous'"
    ).fetchone()[0]
    record_target(env.conn, project_key=PROJECT, target_kind="artifact", target_id="ar_previous",
                  prior_status="VERIFIED", reason="NOISE_COHORT", artifact_version=1,
                  body_hash=body, evidence_hash=text_digest(withdrawn))
    env.conn.commit()
    ctx = SimpleNamespace(conn=env.conn, proj=env.proj, config=_cfg(), run_id="r1",
                          private_backend=True)
    assert bool(check_i16(ctx)) is more
    assert _rollup(env)["memory_maps_compiled"] == int(more)
    assert check_i16(ctx) == []
    if more:
        aid, digest = env.conn.execute(
            "SELECT artifact_id, body_hash FROM artifacts WHERE kind='memory_map'"
        ).fetchone()
        overview = env.store.get_text(digest)
        assert SECRET not in overview and "hazel" not in overview
        assert NEIGHBOUR in overview and CLEAN in overview
        assert {r[0] for r in env.conn.execute(
            "SELECT span_ref FROM artifact_evidence WHERE artifact_id=?", (aid,)
        )} == {refs["c-next", 0], refs["c-keep", 0]}
