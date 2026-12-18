-- 008_suppressions_and_canonical_docs: durable operator suppressions, the canonical-doc
-- federation manifest, and an active_decisions view that honors both tombstone kinds.
--
-- * artifact_suppressions tombstones a decision or artifact by id AND records the evidence
--   digest it was suppressed with, so a remap that mints a new id for the same evidence
--   never resurrects it. Artifact rows keep version/body/evidence proof (like liveness).
-- * evidence_suppressions tombstones raw evidence: a turn range of a conversation, or the
--   whole conversation (turn_start = turn_end = -1). Ranges are inclusive SpanRef turns.
-- * canonical_docs is the board-independent manifest of federated canonical documents;
--   it never touches artifacts / decision_records / sink_outbox, so verify (I1..I16) and
--   replay --verify stay isolated from federation.
--
-- decision_records and project_folds are never mutated here: suppression only hides rows
-- through the active_decisions view (replay --verify re-materializes the raw fold log).

CREATE TABLE IF NOT EXISTS artifact_suppressions (
    project_key      TEXT NOT NULL,
    target_kind      TEXT NOT NULL CHECK (target_kind IN ('decision', 'artifact')),
    target_id        TEXT NOT NULL,
    cohort           TEXT NOT NULL DEFAULT '',
    reason           TEXT NOT NULL
                     CHECK (reason IN ('TIER0_COMPLIANCE', 'PROJECT_STOPPED', 'BIO_CORRECTION',
                                       'NOISE_COHORT', 'OPERATOR_RETRACT')),
    prior_status     TEXT NOT NULL,
    artifact_version INTEGER CHECK (artifact_version IS NULL OR artifact_version >= 1),
    body_hash        TEXT,
    evidence_hash    TEXT CHECK (evidence_hash IS NULL OR length(evidence_hash) = 64),
    evidence_digest  TEXT CHECK (evidence_digest IS NULL OR length(evidence_digest) = 64),
    suppressed_at    TEXT NOT NULL,
    PRIMARY KEY (project_key, target_kind, target_id),
    CHECK ((target_kind = 'decision' AND artifact_version IS NULL AND body_hash IS NULL)
        OR (target_kind = 'artifact' AND artifact_version IS NOT NULL AND body_hash IS NOT NULL
            AND evidence_hash IS NOT NULL))
);
CREATE INDEX IF NOT EXISTS ix_suppression_target
    ON artifact_suppressions (target_kind, target_id);
CREATE INDEX IF NOT EXISTS ix_suppression_digest
    ON artifact_suppressions (evidence_digest) WHERE evidence_digest IS NOT NULL;

CREATE TABLE IF NOT EXISTS evidence_suppressions (
    conv_id        TEXT NOT NULL,
    turn_start     INTEGER NOT NULL,
    turn_end       INTEGER NOT NULL,
    cohort         TEXT NOT NULL DEFAULT '',
    reason         TEXT NOT NULL
                   CHECK (reason IN ('TIER0_COMPLIANCE', 'PROJECT_STOPPED', 'BIO_CORRECTION',
                                     'NOISE_COHORT', 'OPERATOR_RETRACT')),
    suppressed_at  TEXT NOT NULL,
    PRIMARY KEY (conv_id, turn_start, turn_end),
    CHECK ((turn_start = -1 AND turn_end = -1) OR (turn_start >= 0 AND turn_end >= turn_start))
);

CREATE TABLE IF NOT EXISTS canonical_docs (
    doc_key            TEXT PRIMARY KEY,
    repo_slug          TEXT NOT NULL,
    rel_path           TEXT NOT NULL,
    git_commit         TEXT,
    blob_hash          TEXT NOT NULL CHECK (length(blob_hash) = 64),
    payload_hash       TEXT CHECK (payload_hash IS NULL OR length(payload_hash) = 64),
    origin_type        TEXT NOT NULL DEFAULT 'canonical_doc',
    source_key         TEXT NOT NULL,
    space              TEXT NOT NULL,
    lane               TEXT NOT NULL CHECK (lane IN ('cloud', 'local_only', 'private')),
    generation         INTEGER NOT NULL DEFAULT 0 CHECK (generation >= 0),
    remote_doc_id      TEXT,
    remote_version_id  TEXT,
    status             TEXT NOT NULL
                       CHECK (status IN ('PENDING', 'SYNCED', 'PURGED', 'FAILED', 'BLOCKED')),
    updated_at         TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_canonical_docs_repo ON canonical_docs (repo_slug, status);

-- Suppression and outbox-hydration lookups go by artifact.
CREATE INDEX IF NOT EXISTS ix_sink_outbox_artifact
    ON sink_outbox (artifact_id, sink_id, route_id, op, state);

-- One row per (decision, cited SpanRef): conv_id and inclusive turn bounds parsed from
-- '<conv_id>:<turn_start>-<turn_end>#<char_start>-<char_end>@<digest8>' (the conv id is
-- everything before the last ':', whose tail only holds [0-9a-f#@-]).
CREATE VIEW IF NOT EXISTS decision_span_refs AS
    SELECT d.decision_id, d.project_key, j.value AS span_ref,
           substr(rtrim(j.value, '0123456789abcdef-#@'), 1,
                  length(rtrim(j.value, '0123456789abcdef-#@')) - 1) AS conv_id,
           CAST(substr(j.value, length(rtrim(j.value, '0123456789abcdef-#@')) + 1,
                       instr(substr(j.value, length(rtrim(j.value, '0123456789abcdef-#@')) + 1),
                             '-') - 1) AS INTEGER) AS turn_start,
           CAST(substr(substr(j.value, length(rtrim(j.value, '0123456789abcdef-#@')) + 1),
                       instr(substr(j.value, length(rtrim(j.value, '0123456789abcdef-#@')) + 1),
                             '-') + 1,
                       instr(substr(j.value, length(rtrim(j.value, '0123456789abcdef-#@')) + 1),
                             '#')
                       - instr(substr(j.value, length(rtrim(j.value, '0123456789abcdef-#@')) + 1),
                               '-') - 1) AS INTEGER) AS turn_end
    FROM decision_records d,
         json_each(CASE WHEN json_valid(d.span_refs_json) THEN d.span_refs_json ELSE '[]' END) j
    WHERE j.type = 'text' AND instr(j.value, ':') > 0 AND instr(j.value, '#') > 0;

DROP VIEW IF EXISTS active_decisions;
CREATE VIEW active_decisions AS
    SELECT d.* FROM decision_records d WHERE d.status = 'ACTIVE'
    AND NOT EXISTS (SELECT 1 FROM liveness_retractions r
                    WHERE r.project_key = d.project_key AND r.target_kind = 'decision'
                      AND r.target_id = d.decision_id)
    AND NOT EXISTS (SELECT 1 FROM artifact_suppressions s
                    WHERE s.project_key = d.project_key AND s.target_kind = 'decision'
                      AND s.target_id = d.decision_id)
    AND NOT (
        EXISTS (SELECT 1 FROM evidence_suppressions)
        AND EXISTS (SELECT 1 FROM decision_span_refs x WHERE x.decision_id = d.decision_id)
        AND NOT EXISTS (
            SELECT 1 FROM decision_span_refs x WHERE x.decision_id = d.decision_id
            AND NOT EXISTS (
                SELECT 1 FROM evidence_suppressions e
                WHERE e.conv_id = x.conv_id
                  AND (e.turn_start = -1
                       OR (x.turn_start >= e.turn_start AND x.turn_end <= e.turn_end))
            )
        )
    );
