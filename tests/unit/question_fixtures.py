"""An open question recorded on a synthetic board the way a real run's fold records one.

Test helper only. :func:`fold_question` writes what an ``OPEN_MYSTERY`` op leaves behind: a
completed run whose ledger holds every cited conversation, pinned by the production pin
writer (:func:`~aitopsy.evidence.projection_history.pin_run_evidence`) from the projection
as it stands, the fold op recording the exact text, its citations, folded floor lane and
buckets, and the open question row itself. Rows an older build could leave behind (no op,
no citation, no pin) are written by the tests that need them.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path

from aitopsy.domain.evidence import SpanRef
from aitopsy.evidence.projection_history import pin_run_evidence

RUN = "run-question-proof"


def fold_question(board: Path, projection: Path, project: str, mystery_id: str,
                  question: str, refs: Sequence[str], *, seq: int, run_id: str = RUN,
                  floor: str = "local_only", buckets: Sequence[str] = ("general_dev",),
                  created_at: str = "2026-01-01T00:00:00Z") -> None:
    """Record ``question`` citing ``refs`` as fold op ``seq`` of ``run_id`` (pinned)."""
    cited = sorted(set(refs))
    with closing(sqlite3.connect(board)) as db, closing(sqlite3.connect(projection)) as proj:
        db.execute("INSERT OR IGNORE INTO runs (run_id, status, created_at) "
                   "VALUES (?, 'COMPLETED', ?)", (run_id, created_at))
        for conv in sorted({SpanRef.parse(r).conv_id for r in cited}):
            (turns,) = db.execute("SELECT COUNT(*) FROM events WHERE conv_id = ?",
                                  (conv,)).fetchone()
            db.execute("INSERT OR IGNORE INTO chat_ledger (run_id, conv_id, state, turn_count, "
                       "segment_count, updated_at) VALUES (?, ?, 'MAPPED_SIGNAL', ?, 1, ?)",
                       (run_id, conv, int(turns), created_at))
        db.commit()
        pin_run_evidence(db, proj, run_id)
        payload = {"text": question, "span_refs": cited, "floor_lane": floor,
                   "buckets": list(buckets), "kind_group": "synthesis"}
        db.execute("INSERT INTO project_folds (project_key, seq, run_id, op_kind, new_id, "
                   "payload_json, created_at) VALUES (?, ?, ?, 'OPEN_MYSTERY', ?, ?, ?)",
                   (project, seq, run_id, mystery_id, json.dumps(payload, sort_keys=True),
                    created_at))
        db.execute("INSERT INTO open_mysteries (mystery_id, project_key, question, "
                   "span_refs_json, created_at) VALUES (?, ?, ?, ?, ?)",
                   (mystery_id, project, question, json.dumps(cited), created_at))
        db.commit()


__all__ = ["RUN", "fold_question"]
