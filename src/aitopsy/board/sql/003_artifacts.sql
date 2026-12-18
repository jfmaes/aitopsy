-- 003_artifacts: Project Fold, candidates, compiled artifacts, and the sink outbox.

CREATE TABLE project_folds (
    project_key     TEXT NOT NULL,
    seq             INTEGER NOT NULL CHECK (seq >= 0),
    run_id          TEXT REFERENCES runs (run_id),
    op_kind         TEXT NOT NULL
                    CHECK (op_kind IN ('ADD_DECISION', 'SUPERSEDE', 'OPEN_MYSTERY',
                                       'RESOLVE_MYSTERY', 'NOOP')),
    target_id       TEXT,
    new_id          TEXT,
    payload_json    TEXT NOT NULL DEFAULT '{}',
    created_at      TEXT NOT NULL,
    PRIMARY KEY (project_key, seq)
);

CREATE TABLE decision_records (
    decision_id     TEXT PRIMARY KEY,
    project_key     TEXT NOT NULL,
    statement       TEXT NOT NULL,
    status          TEXT NOT NULL DEFAULT 'ACTIVE' CHECK (status IN ('ACTIVE', 'SUPERSEDED')),
    superseded_by   TEXT REFERENCES decision_records (decision_id),
    span_refs_json  TEXT NOT NULL DEFAULT '[]',
    created_at      TEXT NOT NULL,
    CHECK (superseded_by IS NULL OR superseded_by <> decision_id),
    CHECK (status = 'ACTIVE' OR superseded_by IS NOT NULL)
);
CREATE INDEX idx_decisions_project ON decision_records (project_key, status);

CREATE TABLE open_mysteries (
    mystery_id      TEXT PRIMARY KEY,
    project_key     TEXT NOT NULL,
    question        TEXT NOT NULL,
    status          TEXT NOT NULL DEFAULT 'OPEN' CHECK (status IN ('OPEN', 'RESOLVED')),
    resolved_by     TEXT,
    span_refs_json  TEXT NOT NULL DEFAULT '[]',
    created_at      TEXT NOT NULL,
    CHECK (status = 'OPEN' OR resolved_by IS NOT NULL)
);

CREATE TABLE candidates (
    candidate_id    TEXT PRIMARY KEY,
    run_id          TEXT NOT NULL REFERENCES runs (run_id),
    conv_id         TEXT NOT NULL,
    segment_idx     INTEGER NOT NULL,
    kind            TEXT NOT NULL,
    claim           TEXT NOT NULL,
    quote           TEXT NOT NULL,
    span_ref        TEXT NOT NULL,
    anchors_json    TEXT NOT NULL DEFAULT '[]',
    task_class      TEXT,
    correction      TEXT,
    project_key     TEXT,
    ts              TEXT,
    created_at      TEXT NOT NULL,
    FOREIGN KEY (run_id, conv_id, segment_idx)
        REFERENCES segment_ledger (run_id, conv_id, segment_idx)
);
CREATE INDEX idx_candidates_project ON candidates (project_key, ts);

CREATE TABLE artifacts (
    artifact_id     TEXT PRIMARY KEY,
    kind            TEXT NOT NULL
                    CHECK (kind IN ('knowledge_doc', 'skill', 'workflow', 'hook', 'rule',
                                    'prompt_template', 'memory_map', 'config_patch')),
    title           TEXT NOT NULL,
    body_hash       TEXT NOT NULL REFERENCES objects (hash),
    privacy_lane    TEXT NOT NULL CHECK (privacy_lane IN ('cloud', 'local_only', 'private')),
    status          TEXT NOT NULL DEFAULT 'DRAFT'
                    CHECK (status IN ('DRAFT', 'VERIFIED', 'PUBLISHED', 'RETRACTED', 'ARCHIVED')),
    version         INTEGER NOT NULL DEFAULT 1 CHECK (version >= 1),
    synthesized_code_share REAL NOT NULL DEFAULT 0
                    CHECK (synthesized_code_share >= 0 AND synthesized_code_share <= 1),
    run_id          TEXT REFERENCES runs (run_id),
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL
);

CREATE TABLE artifact_evidence (
    artifact_id     TEXT NOT NULL REFERENCES artifacts (artifact_id),
    span_ref        TEXT NOT NULL,
    role            TEXT NOT NULL DEFAULT 'support'
                    CHECK (role IN ('support', 'pullback', 'counterexample', 'supersedes')),
    verified        INTEGER NOT NULL DEFAULT 0 CHECK (verified IN (0, 1)),
    PRIMARY KEY (artifact_id, span_ref, role)
);

-- Transactional outbox: one row per logical delivery, keyed by SHA-256 idempotency key.
CREATE TABLE sink_outbox (
    outbox_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    idempotency_key  TEXT NOT NULL UNIQUE CHECK (length(idempotency_key) = 64),
    sink_id          TEXT NOT NULL,
    artifact_id      TEXT NOT NULL,
    op               TEXT NOT NULL CHECK (op IN ('UPSERT', 'RETRACT')),
    payload_hash     TEXT NOT NULL,
    privacy_lane     TEXT NOT NULL DEFAULT 'local_only'
                     CHECK (privacy_lane IN ('cloud', 'local_only', 'private')),
    state            TEXT NOT NULL DEFAULT 'PENDING'
                     CHECK (state IN ('PENDING', 'IN_FLIGHT', 'COMMITTED',
                                      'FAILED_RETRYABLE', 'RETRACTED')),
    attempts         INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
    last_error       TEXT,
    next_attempt_at  REAL NOT NULL DEFAULT 0,
    created_at       TEXT NOT NULL,
    updated_at       TEXT NOT NULL
);
CREATE INDEX idx_sink_outbox_ready ON sink_outbox (sink_id, state, next_attempt_at);

CREATE TABLE sink_receipts (
    receipt_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    outbox_id       INTEGER NOT NULL REFERENCES sink_outbox (outbox_id),
    sink_id         TEXT NOT NULL,
    status          TEXT NOT NULL
                    CHECK (status IN ('COMMITTED', 'ACCEPTED_ASYNC', 'RETRACTED', 'REJECTED')),
    remote_id       TEXT,
    content_hash    TEXT,
    receipt_json    TEXT NOT NULL DEFAULT '{}',
    recorded_at     TEXT NOT NULL
);
CREATE INDEX idx_sink_receipts_outbox ON sink_receipts (outbox_id);

CREATE TABLE sync_cursors (
    sink_id         TEXT NOT NULL,
    scope           TEXT NOT NULL,
    cursor          TEXT NOT NULL,
    updated_at      TEXT NOT NULL,
    PRIMARY KEY (sink_id, scope)
);
