-- 012_map_omission_receipts: bounded Map submit receipts and omission ledgers.
-- Additive only: earlier tables, views and migrations are untouched and no row is
-- backfilled, so a board planned before 012 simply has no receipts for its runs.
--
-- Every row holds codes, counts and opaque ids only -- never claim, quote, prompt or
-- transcript text -- so review commands can count and point without a second copy of
-- unsupported or private material. Rows are append-only per (run, pack, attempt).
--
-- * map_unit_receipts: one row per unit of a validated submission attempt. outcome
--   COMMITTED / RESLICED (the unit was dispositioned; RESLICED also re-queued its tail),
--   RETRY (the whole unit goes back for another attempt) or QUARANTINED (attempts spent).
--   submitted / accepted / pruned count the worker's candidates; withheld_turns,
--   hidden_turns, elided_turns, elided_chars and incomplete_turns describe what the
--   reader was not shown; checks lists the failing check codes of a RETRY/QUARANTINED
--   unit. reader is 'ordinary' or 'private' (an explicitly private worker).
-- * map_candidate_omissions: each candidate pruned from a unit that still committed,
--   with its index in the worker's candidates[], the failed check, a bounded reason code,
--   the declared kind, a bound quote_turn and, for a quote that was located in a visible
--   excerpt and is not a profile or injection case, its verified SpanRef (evidence_ref).
-- * map_turn_omissions: recoverable per-turn omissions of a committed unit:
--   profile_withheld (shown only to an explicitly private reader), elided (part of a long
--   turn outside the shown excerpts) and incomplete (truncated tool output), with the
--   number of characters concerned.
CREATE TABLE IF NOT EXISTS map_unit_receipts (
    run_id            TEXT NOT NULL,
    pack_id           TEXT NOT NULL,
    attempt           INTEGER NOT NULL CHECK (attempt >= 0),
    conv_id           TEXT NOT NULL,
    segment_idx       INTEGER NOT NULL CHECK (segment_idx >= 0),
    outcome           TEXT NOT NULL
                      CHECK (outcome IN ('COMMITTED', 'RESLICED', 'RETRY', 'QUARANTINED')),
    ledger_state      TEXT NOT NULL CHECK (length(ledger_state) BETWEEN 1 AND 32),
    reader            TEXT NOT NULL CHECK (reader IN ('ordinary', 'private')),
    render_version    TEXT NOT NULL CHECK (length(render_version) BETWEEN 1 AND 32),
    submitted         INTEGER NOT NULL DEFAULT 0 CHECK (submitted >= 0),
    accepted          INTEGER NOT NULL DEFAULT 0 CHECK (accepted >= 0),
    pruned            INTEGER NOT NULL DEFAULT 0 CHECK (pruned >= 0),
    withheld_turns    INTEGER NOT NULL DEFAULT 0 CHECK (withheld_turns >= 0),
    hidden_turns      INTEGER NOT NULL DEFAULT 0 CHECK (hidden_turns >= 0),
    elided_turns      INTEGER NOT NULL DEFAULT 0 CHECK (elided_turns >= 0),
    elided_chars      INTEGER NOT NULL DEFAULT 0 CHECK (elided_chars >= 0),
    incomplete_turns  INTEGER NOT NULL DEFAULT 0 CHECK (incomplete_turns >= 0),
    checks            TEXT NOT NULL DEFAULT '' CHECK (length(checks) <= 256),
    recorded_at       TEXT NOT NULL,
    PRIMARY KEY (run_id, pack_id, attempt, conv_id, segment_idx)
);
CREATE INDEX IF NOT EXISTS ix_map_unit_receipts_unit
    ON map_unit_receipts (run_id, conv_id, segment_idx);

CREATE TABLE IF NOT EXISTS map_candidate_omissions (
    run_id            TEXT NOT NULL,
    pack_id           TEXT NOT NULL,
    attempt           INTEGER NOT NULL CHECK (attempt >= 0),
    conv_id           TEXT NOT NULL,
    segment_idx       INTEGER NOT NULL CHECK (segment_idx >= 0),
    candidate_index   INTEGER NOT NULL CHECK (candidate_index BETWEEN 0 AND 9999),
    check_code        TEXT NOT NULL
                      CHECK (check_code IN ('C0_schema', 'C3_quote', 'C4_specificity',
                                            'C8_injection', 'C9_classification',
                                            'C10_grounding')),
    reason            TEXT NOT NULL CHECK (length(reason) BETWEEN 1 AND 64),
    kind              TEXT CHECK (kind IS NULL OR kind IN (
                          'knowledge_doc', 'skill', 'workflow', 'hook', 'rule',
                          'prompt_template', 'memory_map', 'config_patch', 'preference')),
    quote_turn        INTEGER CHECK (quote_turn IS NULL OR quote_turn >= 0),
    evidence_ref      TEXT CHECK (evidence_ref IS NULL OR length(evidence_ref) <= 200),
    recorded_at       TEXT NOT NULL,
    PRIMARY KEY (run_id, pack_id, attempt, conv_id, segment_idx, candidate_index)
);
CREATE INDEX IF NOT EXISTS ix_map_candidate_omissions_unit
    ON map_candidate_omissions (run_id, conv_id, segment_idx);

CREATE TABLE IF NOT EXISTS map_turn_omissions (
    run_id            TEXT NOT NULL,
    pack_id           TEXT NOT NULL,
    attempt           INTEGER NOT NULL CHECK (attempt >= 0),
    conv_id           TEXT NOT NULL,
    segment_idx       INTEGER NOT NULL CHECK (segment_idx >= 0),
    turn_index        INTEGER NOT NULL CHECK (turn_index >= 0),
    reason            TEXT NOT NULL
                      CHECK (reason IN ('profile_withheld', 'elided', 'incomplete')),
    chars             INTEGER NOT NULL CHECK (chars >= 0),
    recorded_at       TEXT NOT NULL,
    PRIMARY KEY (run_id, pack_id, attempt, conv_id, segment_idx, turn_index, reason)
);
CREATE INDEX IF NOT EXISTS ix_map_turn_omissions_turn
    ON map_turn_omissions (conv_id, turn_index, reason);
