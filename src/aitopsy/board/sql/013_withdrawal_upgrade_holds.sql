-- 013_withdrawal_upgrade_holds: withdrawals an older build may have left on shifted turns.
--
-- Builds before this migration (0.1.0 at schema 008/009, 0.2.0 candidates at 010-012)
-- replaced a re-imported conversation's recorded events in place and never moved a recorded
-- turn range. Once such a build re-imported a conversation at another source revision, a
-- range on it -- an evidence block, or a SpanRef of a suppressed decision or of a suppressed
-- artifact's verified evidence (memory-map rollups excepted) -- may name the turns of an
-- earlier version, and today's events cannot tell which.
--
-- First, inside this migration's writer transaction and before the statement below, the
-- migration runner records one whole-conversation evidence block per such conversation
-- (aitopsy.board.withdrawal_upgrade): the withdrawal's own reason and the cohort
-- 'upgrade-withdrawals:conservative'. No earlier row is changed or removed.
--
-- The index serves the per-conversation revision lookups and marks an upgraded board: from
-- here on a re-import keeps every withdrawal on its evidence, so only a board without it is
-- judged again (in memory, by the commands that never migrate).
CREATE INDEX IF NOT EXISTS ix_run_evidence_pins_revision
    ON run_evidence_pins (conv_id, source_revision);
