-- 005_wave5_routing_budgets_meta: budget deferral, lane/bucket routing, usage, episode notes.
--
-- SQLite cannot ALTER a CHECK constraint, so chat_ledger and segment_ledger are
-- rebuilt (create new -> copy -> drop old -> rename) to admit EXCLUDED_BUDGET_DEFERRED.
-- The runner executes this with foreign_keys = OFF (a no-op inside a transaction,
-- so it is toggled outside) and runs PRAGMA foreign_key_check before COMMIT.
-- Child tables (segment_ledger, candidates, false_neg_audit) reference the parents
-- by name, so their foreign keys bind to the rebuilt tables after the rename.

-- -- chat_ledger --------------------------------------------------------------------
CREATE TABLE chat_ledger_v5 (
    run_id          TEXT NOT NULL REFERENCES runs (run_id),
    conv_id         TEXT NOT NULL REFERENCES conversations (conv_id),
    state           TEXT NOT NULL
                    CHECK (state IN ('PENDING', 'LEASED', 'RETRY_PENDING',
                                     'MAPPED_SIGNAL', 'MAPPED_NO_SIGNAL',
                                     'EXCLUDED_DUPLICATE_LINEAGE', 'EXCLUDED_DUPLICATE_PREFIX',
                                     'EXCLUDED_USER', 'EXCLUDED_PRIVATE_DEFERRED',
                                     'EXCLUDED_BUDGET_DEFERRED',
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
INSERT INTO chat_ledger_v5 (run_id, conv_id, state, turn_count, segment_count, lineage_of,
                            reason, version, updated_at)
SELECT run_id, conv_id, state, turn_count, segment_count, lineage_of, reason, version,
       updated_at
FROM chat_ledger;
DROP TABLE chat_ledger;
ALTER TABLE chat_ledger_v5 RENAME TO chat_ledger;
CREATE INDEX idx_chat_ledger_state ON chat_ledger (run_id, state);

-- -- segment_ledger (+ budget sizing and lane/project pinning) ------------------------
CREATE TABLE segment_ledger_v5 (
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
                                       'EXCLUDED_BUDGET_DEFERRED',
                                       'EXCLUDED_EMPTY', 'UNPARSEABLE', 'QUARANTINED')),
    pack_id           TEXT,
    knowledge_verdict TEXT CHECK (knowledge_verdict IN ('SIGNAL', 'NO_SIGNAL')),
    lineage_of        TEXT,
    reason            TEXT,
    version           INTEGER NOT NULL DEFAULT 0,
    updated_at        TEXT NOT NULL,
    char_count        INTEGER NOT NULL DEFAULT 0 CHECK (char_count >= 0),
    pinned_lane       TEXT CHECK (pinned_lane IS NULL
                                  OR pinned_lane IN ('cloud', 'local_only', 'private')),
    pinned_project    TEXT,
    source_rev        TEXT,
    PRIMARY KEY (run_id, conv_id, segment_idx),
    FOREIGN KEY (run_id, conv_id) REFERENCES chat_ledger (run_id, conv_id)
);
INSERT INTO segment_ledger_v5 (run_id, conv_id, segment_idx, turn_start, turn_end, state,
                               pack_id, knowledge_verdict, lineage_of, reason, version,
                               updated_at)
SELECT run_id, conv_id, segment_idx, turn_start, turn_end, state, pack_id, knowledge_verdict,
       lineage_of, reason, version, updated_at
FROM segment_ledger;
DROP TABLE segment_ledger;
ALTER TABLE segment_ledger_v5 RENAME TO segment_ledger;
CREATE INDEX idx_segment_ledger_state ON segment_ledger (run_id, state);
CREATE INDEX idx_segment_ledger_pack ON segment_ledger (pack_id);

-- -- additive columns -----------------------------------------------------------------
ALTER TABLE conversations ADD COLUMN harness TEXT;
ALTER TABLE conversations ADD COLUMN model TEXT;

ALTER TABLE events ADD COLUMN meta_json TEXT NOT NULL DEFAULT '{}';

ALTER TABLE candidates ADD COLUMN recommended_lane TEXT
    CHECK (recommended_lane IS NULL OR recommended_lane IN ('cloud', 'local_only', 'private'));
ALTER TABLE candidates ADD COLUMN bucket TEXT;
ALTER TABLE candidates ADD COLUMN sensitivity_reason TEXT;

ALTER TABLE artifacts ADD COLUMN bucket TEXT;
ALTER TABLE artifacts ADD COLUMN project_key TEXT;

ALTER TABLE sink_outbox ADD COLUMN route_id TEXT;
ALTER TABLE sink_outbox ADD COLUMN claim_token TEXT;
CREATE INDEX idx_sink_outbox_route ON sink_outbox (sink_id, route_id, state);

ALTER TABLE work_packs ADD COLUMN est_tokens INTEGER NOT NULL DEFAULT 0
    CHECK (est_tokens >= 0);

ALTER TABLE runs ADD COLUMN tokens_spent INTEGER NOT NULL DEFAULT 0 CHECK (tokens_spent >= 0);
ALTER TABLE runs ADD COLUMN cost_spent_usd REAL NOT NULL DEFAULT 0.0
    CHECK (cost_spent_usd >= 0);

-- -- per-run episode annotations from Map submissions ---------------------------------
CREATE TABLE episode_annotations (
    run_id           TEXT NOT NULL,
    conv_id          TEXT NOT NULL,
    segment_idx      INTEGER NOT NULL CHECK (segment_idx >= 0),
    turn_start       INTEGER NOT NULL CHECK (turn_start >= 0),
    turn_end         INTEGER NOT NULL CHECK (turn_end >= turn_start),
    intent           TEXT NOT NULL,
    outcome          TEXT NOT NULL
                     CHECK (outcome IN ('resolved', 'partial', 'abandoned', 'unknown')),
    task_class       TEXT,
    corrections_json TEXT NOT NULL DEFAULT '[]',
    PRIMARY KEY (run_id, conv_id, segment_idx, turn_start)
);
CREATE INDEX idx_episode_annotations_conv ON episode_annotations (conv_id, turn_start);
