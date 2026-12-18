-- 006_wave8_thinking_gists_watchdog: thinking rationales, episode gists, and watchdog telemetry.

ALTER TABLE candidates ADD COLUMN rationale TEXT;
ALTER TABLE episode_annotations ADD COLUMN gist TEXT;
ALTER TABLE episode_annotations ADD COLUMN bucket TEXT;

CREATE TABLE IF NOT EXISTS watchdog_events (
    event_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id       TEXT NOT NULL,
    gate         TEXT NOT NULL,
    status       TEXT NOT NULL CHECK (status IN ('PASSED', 'WARNED', 'HALTED')),
    metrics_json TEXT NOT NULL DEFAULT '{}',
    created_at   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_watchdog_run ON watchdog_events (run_id, gate, event_id);
