-- 007_wave9_gaps: incremental source cursors, staged store deltas, chat membership,
-- frozen historical evidence pins, liveness checks/retractions, scoped proposals,
-- per-session observations, and agent feedback.

ALTER TABLE source_stores ADD COLUMN cursor_value TEXT;
ALTER TABLE source_stores ADD COLUMN cursor_at TEXT;
ALTER TABLE source_stores ADD COLUMN cursor_generation INTEGER NOT NULL DEFAULT 0 CHECK (cursor_generation >= 0);
ALTER TABLE source_stores ADD COLUMN cursor_scope_hash TEXT;
ALTER TABLE source_stores ADD COLUMN cursor_snapshot_id TEXT REFERENCES snapshots(snapshot_id);

CREATE INDEX IF NOT EXISTS idx_candidates_span_ref ON candidates(span_ref);

CREATE TABLE IF NOT EXISTS run_store_deltas (
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    store_id TEXT NOT NULL REFERENCES source_stores(store_id),
    snapshot_id TEXT NOT NULL REFERENCES snapshots(snapshot_id),
    mode TEXT NOT NULL CHECK (mode IN ('FULL','DELTA')),
    phase TEXT NOT NULL CHECK (phase IN ('STAGED','COMMITTED','ABANDONED')),
    base_generation INTEGER NOT NULL CHECK (base_generation >= 0),
    scope_hash TEXT NOT NULL CHECK (length(scope_hash) = 64),
    next_value TEXT NOT NULL,
    next_at TEXT NOT NULL,
    changes_json TEXT NOT NULL,
    PRIMARY KEY (run_id, store_id)
);
CREATE UNIQUE INDEX IF NOT EXISTS uq_delta_pending_store
    ON run_store_deltas(store_id) WHERE mode = 'DELTA' AND phase = 'STAGED';

CREATE TABLE IF NOT EXISTS source_chat_members (
    store_id TEXT NOT NULL REFERENCES source_stores(store_id),
    native_hash TEXT NOT NULL CHECK (length(native_hash) = 64),
    conv_id TEXT NOT NULL REFERENCES conversations(conv_id),
    snapshot_id TEXT NOT NULL REFERENCES snapshots(snapshot_id),
    PRIMARY KEY (store_id, native_hash)
);
CREATE INDEX IF NOT EXISTS ix_member_conv ON source_chat_members(conv_id, store_id);

CREATE TABLE IF NOT EXISTS run_evidence_pins (
    run_id TEXT NOT NULL,
    conv_id TEXT NOT NULL,
    pin_hash TEXT NOT NULL CHECK (length(pin_hash) = 64),
    source_revision TEXT NOT NULL,
    project_key TEXT,
    privacy_lane TEXT NOT NULL CHECK (privacy_lane IN ('cloud','local_only','private')),
    turn_count INTEGER NOT NULL CHECK (turn_count >= 0),
    PRIMARY KEY (run_id, conv_id),
    FOREIGN KEY (run_id, conv_id) REFERENCES chat_ledger(run_id, conv_id)
);

CREATE TABLE IF NOT EXISTS liveness_checks (
    check_id INTEGER PRIMARY KEY,
    project_key TEXT NOT NULL,
    target_kind TEXT NOT NULL CHECK (target_kind IN ('decision','artifact')),
    target_id TEXT NOT NULL,
    subject_hash TEXT NOT NULL CHECK (length(subject_hash) = 64),
    git_head TEXT NOT NULL CHECK (length(git_head) IN (40,64)),
    privacy_lane TEXT NOT NULL CHECK (privacy_lane IN ('cloud','local_only','private')),
    status TEXT NOT NULL CHECK (status IN ('LIVE','PARTIAL_DRIFT','STALE_DRIFT','UNBOUND')),
    live_n INTEGER NOT NULL CHECK (live_n >= 0),
    missing_n INTEGER NOT NULL CHECK (missing_n >= 0),
    unknown_n INTEGER NOT NULL CHECK (unknown_n >= 0),
    checked_at TEXT NOT NULL,
    UNIQUE (project_key,target_kind,target_id,subject_hash,git_head)
);
CREATE INDEX IF NOT EXISTS ix_liveness_latest
    ON liveness_checks(project_key,target_kind,target_id,checked_at DESC,check_id DESC);

CREATE TABLE IF NOT EXISTS liveness_retractions (
    project_key TEXT NOT NULL,
    target_kind TEXT NOT NULL CHECK (target_kind IN ('decision','artifact')),
    target_id TEXT NOT NULL,
    check_id INTEGER NOT NULL REFERENCES liveness_checks(check_id),
    reason TEXT NOT NULL CHECK (reason IN ('STALE_DRIFT','OWNER_STALE')),
    next_fold_seq INTEGER NOT NULL CHECK (next_fold_seq >= 0),
    prior_status TEXT NOT NULL,
    artifact_version INTEGER,
    body_hash TEXT REFERENCES objects(hash),
    evidence_hash TEXT,
    retracted_at TEXT NOT NULL,
    PRIMARY KEY (project_key,target_kind,target_id),
    CHECK ((target_kind = 'decision' AND prior_status = 'ACTIVE'
            AND artifact_version IS NULL AND body_hash IS NULL AND evidence_hash IS NULL)
        OR (target_kind = 'artifact' AND prior_status IN ('VERIFIED','PUBLISHED')
            AND artifact_version IS NOT NULL AND artifact_version >= 1
            AND body_hash IS NOT NULL AND evidence_hash IS NOT NULL
            AND length(evidence_hash) = 64))
);
CREATE VIEW IF NOT EXISTS active_decisions AS
    SELECT d.* FROM decision_records d WHERE d.status = 'ACTIVE'
    AND NOT EXISTS (SELECT 1 FROM liveness_retractions r
                    WHERE r.project_key = d.project_key AND r.target_kind = 'decision'
                      AND r.target_id = d.decision_id);

ALTER TABLE utilization_proposals ADD COLUMN project_key TEXT;
ALTER TABLE utilization_proposals ADD COLUMN privacy_lane TEXT CHECK (privacy_lane IN ('cloud','local_only','private'));
ALTER TABLE utilization_proposals ADD COLUMN observation_spec_json TEXT;
ALTER TABLE intervention_observations ADD COLUMN conv_id TEXT REFERENCES conversations(conv_id);
CREATE UNIQUE INDEX IF NOT EXISTS uq_observation_session
    ON intervention_observations(intervention_id,conv_id) WHERE conv_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS ix_proposal_scope_rank
    ON utilization_proposals(project_key,status,rank_score DESC,proposal_id);

CREATE TABLE IF NOT EXISTS agent_feedback (
    feedback_id TEXT PRIMARY KEY NOT NULL CHECK (length(feedback_id) = 64),
    project_key TEXT NOT NULL,
    privacy_lane TEXT NOT NULL CHECK (privacy_lane IN ('cloud','local_only','private')),
    target_kind TEXT NOT NULL CHECK (target_kind IN ('intervention','decision','artifact')),
    target_id TEXT NOT NULL,
    verdict TEXT NOT NULL CHECK (verdict IN ('stale','helpful','harmful')),
    note TEXT NOT NULL CHECK (length(note) <= 512),
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_feedback_target
    ON agent_feedback(project_key,target_kind,target_id,privacy_lane,verdict);
