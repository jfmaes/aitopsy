-- 001_evidence: discovered stores, closed snapshots, manifests, and evidence identity.
-- Timestamps are ISO-8601 UTC strings; *_json columns hold canonical JSON.

CREATE TABLE source_stores (
    store_id        TEXT PRIMARY KEY,
    adapter_id      TEXT NOT NULL,
    root_path       TEXT NOT NULL,
    kind            TEXT NOT NULL,
    status          TEXT NOT NULL
                    CHECK (status IN ('READY', 'DETECTED_UNSUPPORTED', 'LOCKED', 'EMPTY')),
    schema_version  TEXT,
    fingerprint     TEXT,
    included        INTEGER NOT NULL DEFAULT 1 CHECK (included IN (0, 1)),
    discovered_at   TEXT NOT NULL,
    metadata_json   TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE snapshots (
    snapshot_id     TEXT PRIMARY KEY,
    store_id        TEXT NOT NULL REFERENCES source_stores (store_id),
    method          TEXT NOT NULL
                    CHECK (method IN ('sqlite_backup', 'file_copy', 'archive_member',
                                      'windows_helper', 'immutable_read')),
    path            TEXT NOT NULL,
    digest          TEXT NOT NULL,
    size_bytes      INTEGER NOT NULL DEFAULT 0 CHECK (size_bytes >= 0),
    quick_check_ok  INTEGER CHECK (quick_check_ok IN (0, 1)),
    watermark_json  TEXT NOT NULL DEFAULT '{}',
    created_at      TEXT NOT NULL
);
CREATE INDEX idx_snapshots_store ON snapshots (store_id, created_at);

-- Frozen per-snapshot chat manifests (the raw coverage denominator inputs).
CREATE TABLE snapshot_manifests (
    manifest_id     TEXT PRIMARY KEY,
    snapshot_id     TEXT NOT NULL UNIQUE REFERENCES snapshots (snapshot_id),
    adapter_id      TEXT NOT NULL,
    chat_count      INTEGER NOT NULL CHECK (chat_count >= 0),
    unreadable_json TEXT NOT NULL DEFAULT '[]',
    manifest_hash   TEXT NOT NULL,
    created_at      TEXT NOT NULL
);

CREATE TABLE conversations (
    conv_id         TEXT PRIMARY KEY,
    store_id        TEXT NOT NULL REFERENCES source_stores (store_id),
    snapshot_id     TEXT REFERENCES snapshots (snapshot_id),
    native_id       TEXT NOT NULL,
    locator         TEXT,
    title           TEXT,
    project_key     TEXT,
    branch_id       TEXT,
    parent_conv_id  TEXT REFERENCES conversations (conv_id),
    turn_count      INTEGER NOT NULL DEFAULT 0 CHECK (turn_count >= 0),
    privacy_lane    TEXT NOT NULL DEFAULT 'local_only'
                    CHECK (privacy_lane IN ('cloud', 'local_only', 'private')),
    started_at      TEXT,
    ended_at        TEXT,
    metadata_json   TEXT NOT NULL DEFAULT '{}',
    UNIQUE (store_id, native_id, branch_id)
);
CREATE INDEX idx_conversations_project ON conversations (project_key, started_at);

CREATE TABLE events (
    event_id        TEXT PRIMARY KEY,
    conv_id         TEXT NOT NULL REFERENCES conversations (conv_id),
    turn_index      INTEGER NOT NULL CHECK (turn_index >= 0),
    author_kind     TEXT NOT NULL
                    CHECK (author_kind IN ('human_typed', 'human_pasted', 'harness_injected',
                                           'assistant', 'tool_call', 'tool_result',
                                           'peer_agent', 'system')),
    message_kind    TEXT NOT NULL DEFAULT 'text',
    trust_tier      TEXT NOT NULL DEFAULT 'UNTRUSTED_TOOL_OR_WEB'
                    CHECK (trust_tier IN ('TRUSTED_USER', 'PEER_AGENT',
                                          'UNTRUSTED_TOOL_OR_WEB', 'SYSTEM_INJECTED')),
    ts              TEXT,
    text_hash       TEXT NOT NULL,
    object_hash     TEXT,
    char_len        INTEGER NOT NULL DEFAULT 0 CHECK (char_len >= 0),
    UNIQUE (conv_id, turn_index)
);

CREATE TABLE occurrences (
    occurrence_id   TEXT PRIMARY KEY,
    snapshot_id     TEXT NOT NULL REFERENCES snapshots (snapshot_id),
    conv_id         TEXT NOT NULL REFERENCES conversations (conv_id),
    event_id        TEXT REFERENCES events (event_id),
    locator         TEXT NOT NULL,
    object_hash     TEXT NOT NULL,
    byte_start      INTEGER CHECK (byte_start IS NULL OR byte_start >= 0),
    byte_end        INTEGER CHECK (byte_end IS NULL OR byte_end >= byte_start)
);
CREATE INDEX idx_occurrences_event ON occurrences (event_id);
CREATE INDEX idx_occurrences_conv ON occurrences (conv_id);

CREATE TABLE episodes (
    episode_id      TEXT PRIMARY KEY,
    conv_id         TEXT NOT NULL REFERENCES conversations (conv_id),
    turn_start      INTEGER NOT NULL CHECK (turn_start >= 0),
    turn_end        INTEGER NOT NULL CHECK (turn_end >= turn_start),
    intent          TEXT NOT NULL,
    outcome         TEXT NOT NULL DEFAULT 'unknown'
                    CHECK (outcome IN ('resolved', 'partial', 'abandoned', 'unknown')),
    task_class      TEXT,
    run_id          TEXT,
    metadata_json   TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX idx_episodes_conv ON episodes (conv_id, turn_start);

-- Typed graph edges: lineage/fork/wrapper/resume between conversations or events.
CREATE TABLE edges (
    src_id          TEXT NOT NULL,
    dst_id          TEXT NOT NULL,
    kind            TEXT NOT NULL
                    CHECK (kind IN ('lineage', 'fork', 'wrapper', 'resume', 'prefix_of',
                                    'derived_from', 'supersedes')),
    weight          REAL,
    evidence_json   TEXT NOT NULL DEFAULT '{}',
    created_at      TEXT NOT NULL,
    PRIMARY KEY (src_id, dst_id, kind),
    CHECK (src_id <> dst_id)
);
CREATE INDEX idx_edges_dst ON edges (dst_id, kind);

-- Records that a literal was parameterized; never stores the raw secret value.
CREATE TABLE redaction_events (
    redaction_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id        TEXT REFERENCES events (event_id),
    rule_id         TEXT NOT NULL,
    secret_kind     TEXT NOT NULL,
    placeholder     TEXT NOT NULL,
    value_hash      TEXT NOT NULL,
    char_start      INTEGER,
    char_end        INTEGER,
    created_at      TEXT NOT NULL
);
CREATE INDEX idx_redaction_event ON redaction_events (event_id);
