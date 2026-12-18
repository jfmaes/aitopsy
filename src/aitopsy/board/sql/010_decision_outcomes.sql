-- 010_decision_outcomes: durable per-decision delivery outcomes and ordered replacements.
-- Additive only: no earlier table, view or migration changes.
--
-- * decision_outcomes records, per (run, decision), what compile did with each ACTIVE
--   decision of the run: DELIVERABLE (an artifact is enqueued or already delivered),
--   HELD (a policy or quality hold), SUPPRESSED (an operator or liveness tombstone), or
--   RETAINED (a superseded decision whose artifact stays live because its replacement
--   is held for a non-mandatory reason). Rows hold stable reason codes and opaque ids
--   only, never claim text, so a later recovery command can act on them.
-- * outbox_successors links each RETRACT that compile enqueued for a superseded decision
--   to the decision that replaced it. mode = 'WAIT' withdraws the old copy only after the
--   replacement committed at the same destination; 'IMMEDIATE' marks a mandatory
--   withdrawal (privacy escalation, correction denial, hard hold) that never waits.
CREATE TABLE IF NOT EXISTS decision_outcomes (
    run_id       TEXT NOT NULL,
    project_key  TEXT NOT NULL,
    decision_id  TEXT NOT NULL,
    artifact_id  TEXT,
    outcome      TEXT NOT NULL
                 CHECK (outcome IN ('DELIVERABLE', 'HELD', 'SUPPRESSED', 'RETAINED')),
    reason       TEXT NOT NULL CHECK (length(reason) BETWEEN 1 AND 64),
    detail_json  TEXT NOT NULL DEFAULT '{}',
    recorded_at  TEXT NOT NULL,
    PRIMARY KEY (run_id, decision_id)
);
CREATE INDEX IF NOT EXISTS ix_decision_outcomes_decision
    ON decision_outcomes (decision_id, run_id);
CREATE INDEX IF NOT EXISTS ix_decision_outcomes_artifact ON decision_outcomes (artifact_id);

CREATE TABLE IF NOT EXISTS outbox_successors (
    outbox_id     INTEGER PRIMARY KEY REFERENCES sink_outbox (outbox_id),
    run_id        TEXT NOT NULL,
    project_key   TEXT NOT NULL,
    decision_id   TEXT NOT NULL,
    successor_id  TEXT NOT NULL,
    mode          TEXT NOT NULL CHECK (mode IN ('WAIT', 'IMMEDIATE')),
    created_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_outbox_successors_run ON outbox_successors (run_id);
CREATE INDEX IF NOT EXISTS ix_outbox_successors_successor ON outbox_successors (successor_id);

-- Supersession chains are walked in both directions when retracting and scoping.
CREATE INDEX IF NOT EXISTS idx_decisions_superseded_by ON decision_records (superseded_by);
