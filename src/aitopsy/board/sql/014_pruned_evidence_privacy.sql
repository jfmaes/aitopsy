-- 014_pruned_evidence_privacy: the restriction a pruned candidate requested, kept text-free.
--
-- A Map candidate the validator pruned leaves no candidate row and no text. When its quote
-- was located, the accepted submission's transaction records here only what it asked of
-- that excerpt: the verified SpanRef, its scope (run, conversation, segment, project), the
-- explicit lane, the bucket and the floor that bucket had under the configuration then in
-- force. Readers fold a record that overlaps a cited excerpt into the strictest lane, like
-- an overlapping candidate's, but it is never a candidate, a member or an id. Additive:
-- readers of an older board without this table see no record.
CREATE TABLE IF NOT EXISTS evidence_restrictions (
    restriction_id   TEXT PRIMARY KEY,
    run_id           TEXT NOT NULL,
    conv_id          TEXT NOT NULL,
    segment_idx      INTEGER NOT NULL,
    project_key      TEXT,
    span_ref         TEXT NOT NULL,
    recommended_lane TEXT,
    bucket           TEXT,
    floor_lane       TEXT,
    created_at       TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_evidence_restrictions_span
    ON evidence_restrictions(span_ref);
CREATE INDEX IF NOT EXISTS idx_evidence_restrictions_run
    ON evidence_restrictions(run_id);

-- The run whose claims restricted a delivered copy owns the urgent RETRACT rows compile
-- targeted to withdraw it (recorded in the same transaction), so `sync --run` of that run
-- confirms the deletion. The copy's own run keeps owning them too. Additive: an older
-- board without this table scopes as before.
CREATE TABLE IF NOT EXISTS outbox_privacy_retracts (
    outbox_id  INTEGER NOT NULL REFERENCES sink_outbox (outbox_id),
    run_id     TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (outbox_id, run_id)
);
CREATE INDEX IF NOT EXISTS idx_outbox_privacy_retracts_run
    ON outbox_privacy_retracts(run_id);
