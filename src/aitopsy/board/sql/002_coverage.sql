-- 002_coverage: content-addressed objects, runs, frozen coverage ledgers, leases, audits.

CREATE TABLE objects (
    hash            TEXT PRIMARY KEY CHECK (length(hash) = 64),
    kind            TEXT NOT NULL,
    size_bytes      INTEGER NOT NULL CHECK (size_bytes >= 0),
    body            BLOB,
    external_path   TEXT,
    created_at      TEXT NOT NULL,
    CHECK ((body IS NULL) <> (external_path IS NULL))
);

CREATE TABLE runs (
    run_id          TEXT PRIMARY KEY,
    status          TEXT NOT NULL DEFAULT 'PLANNED'
                    CHECK (status IN ('PLANNED', 'FROZEN', 'RUNNING', 'COMPLETED',
                                      'FAILED', 'ABANDONED')),
    preset          TEXT,
    plan_json       TEXT NOT NULL DEFAULT '{}',
    budget_json     TEXT NOT NULL DEFAULT '{}',
    segment_turns   INTEGER NOT NULL DEFAULT 50 CHECK (segment_turns >= 1),
    created_at      TEXT NOT NULL,
    frozen_at       TEXT,
    completed_at    TEXT
);

CREATE TABLE chat_ledger (
    run_id          TEXT NOT NULL REFERENCES runs (run_id),
    conv_id         TEXT NOT NULL REFERENCES conversations (conv_id),
    state           TEXT NOT NULL
                    CHECK (state IN ('PENDING', 'LEASED', 'RETRY_PENDING',
                                     'MAPPED_SIGNAL', 'MAPPED_NO_SIGNAL',
                                     'EXCLUDED_DUPLICATE_LINEAGE', 'EXCLUDED_DUPLICATE_PREFIX',
                                     'EXCLUDED_USER', 'EXCLUDED_PRIVATE_DEFERRED',
                                     'EXCLUDED_EMPTY', 'UNPARSEABLE', 'QUARANTINED')),
    turn_count      INTEGER NOT NULL CHECK (turn_count >= 0),
    segment_count   INTEGER NOT NULL CHECK (segment_count >= 0),
    lineage_of      TEXT REFERENCES conversations (conv_id),
    reason          TEXT,
    version         INTEGER NOT NULL DEFAULT 0,
    updated_at      TEXT NOT NULL,
    PRIMARY KEY (run_id, conv_id),
    CHECK (state <> 'EXCLUDED_DUPLICATE_LINEAGE' OR lineage_of IS NOT NULL),
    CHECK (lineage_of IS NULL OR lineage_of <> conv_id)
);
CREATE INDEX idx_chat_ledger_state ON chat_ledger (run_id, state);

CREATE TABLE segment_ledger (
    run_id            TEXT NOT NULL,
    conv_id           TEXT NOT NULL,
    segment_idx       INTEGER NOT NULL CHECK (segment_idx >= 0),
    turn_start        INTEGER NOT NULL CHECK (turn_start >= 0),
    turn_end          INTEGER NOT NULL CHECK (turn_end > turn_start),
    state             TEXT NOT NULL
                      CHECK (state IN ('PENDING', 'LEASED', 'RETRY_PENDING',
                                       'MAPPED_SIGNAL', 'MAPPED_NO_SIGNAL',
                                       'EXCLUDED_DUPLICATE_LINEAGE', 'EXCLUDED_DUPLICATE_PREFIX',
                                       'EXCLUDED_USER', 'EXCLUDED_PRIVATE_DEFERRED',
                                       'EXCLUDED_EMPTY', 'UNPARSEABLE', 'QUARANTINED')),
    pack_id           TEXT,
    knowledge_verdict TEXT CHECK (knowledge_verdict IN ('SIGNAL', 'NO_SIGNAL')),
    lineage_of        TEXT,
    reason            TEXT,
    version           INTEGER NOT NULL DEFAULT 0,
    updated_at        TEXT NOT NULL,
    PRIMARY KEY (run_id, conv_id, segment_idx),
    FOREIGN KEY (run_id, conv_id) REFERENCES chat_ledger (run_id, conv_id)
);
CREATE INDEX idx_segment_ledger_state ON segment_ledger (run_id, state);
CREATE INDEX idx_segment_ledger_pack ON segment_ledger (pack_id);

-- Fenced work leases: lease_token is derived from (pack_id, fence, worker).
CREATE TABLE work_packs (
    pack_id         TEXT PRIMARY KEY,
    run_id          TEXT NOT NULL REFERENCES runs (run_id),
    kind            TEXT NOT NULL,
    units_json      TEXT NOT NULL,
    state           TEXT NOT NULL DEFAULT 'PENDING'
                    CHECK (state IN ('PENDING', 'LEASED', 'DONE', 'FAILED')),
    priority        INTEGER NOT NULL DEFAULT 0,
    fence           INTEGER NOT NULL DEFAULT 0 CHECK (fence >= 0),
    attempts        INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
    lease_token     TEXT UNIQUE,
    lease_owner     TEXT,
    lease_until     REAL,
    submit_hash     TEXT,
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL,
    CHECK (state <> 'LEASED' OR (lease_token IS NOT NULL AND lease_until IS NOT NULL))
);
CREATE INDEX idx_work_packs_claim ON work_packs (state, priority DESC, created_at, pack_id);

CREATE TABLE false_neg_audit (
    audit_id        TEXT PRIMARY KEY,
    run_id          TEXT NOT NULL REFERENCES runs (run_id),
    conv_id         TEXT NOT NULL,
    segment_idx     INTEGER NOT NULL,
    stratum         TEXT NOT NULL,
    seed            TEXT NOT NULL,
    state           TEXT NOT NULL DEFAULT 'SAMPLED'
                    CHECK (state IN ('SAMPLED', 'AUDITED_CLEAN', 'AUDITED_MISS')),
    auditor         TEXT,
    result_json     TEXT NOT NULL DEFAULT '{}',
    sampled_at      TEXT NOT NULL,
    audited_at      TEXT,
    UNIQUE (run_id, conv_id, segment_idx),
    FOREIGN KEY (run_id, conv_id, segment_idx)
        REFERENCES segment_ledger (run_id, conv_id, segment_idx)
);
CREATE INDEX idx_false_neg_audit_stratum ON false_neg_audit (run_id, stratum, state);
