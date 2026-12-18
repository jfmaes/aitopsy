-- 004_utilization_loop: Pillar 4 friction, proposals, closed-loop interventions, onboarding.

CREATE TABLE friction_events (
    friction_id     TEXT PRIMARY KEY,
    detector_id     TEXT NOT NULL
                    CHECK (detector_id IN ('D1', 'D2', 'D3', 'D4', 'D5', 'D6', 'D7', 'D8',
                                           'D9', 'D10', 'D11', 'D12', 'D13', 'D14', 'D15',
                                           'D16')),
    conv_id         TEXT NOT NULL,
    episode_id      TEXT,
    task_class      TEXT,
    severity        REAL NOT NULL CHECK (severity >= 0 AND severity <= 1),
    span_ref        TEXT,
    ts              TEXT,
    payload_json    TEXT NOT NULL DEFAULT '{}',
    created_at      TEXT NOT NULL
);
CREATE INDEX idx_friction_detector ON friction_events (detector_id, task_class);

CREATE TABLE utilization_proposals (
    proposal_id           TEXT PRIMARY KEY,
    detector_id           TEXT NOT NULL,
    actuator_id           TEXT NOT NULL
                          CHECK (actuator_id IN ('A1', 'A2', 'A3', 'A4', 'A5', 'A6', 'A7',
                                                 'A8', 'A9', 'A10')),
    title                 TEXT NOT NULL,
    opportunity_predicate TEXT NOT NULL,
    target_metric         TEXT NOT NULL,
    guardrail_metric      TEXT NOT NULL,
    context_token_cost    INTEGER NOT NULL CHECK (context_token_cost >= 0),
    patch_hash            TEXT,
    evidence_json         TEXT NOT NULL DEFAULT '[]',
    status                TEXT NOT NULL DEFAULT 'OPEN'
                          CHECK (status IN ('OPEN', 'ACCEPTED', 'REJECTED', 'APPLIED',
                                            'REVERTED', 'SUPERSEDED')),
    rank_score            REAL NOT NULL DEFAULT 0,
    created_at            TEXT NOT NULL,
    updated_at            TEXT NOT NULL
);
CREATE INDEX idx_proposals_rank ON utilization_proposals (status, rank_score DESC);

CREATE TABLE interventions (
    intervention_id    TEXT PRIMARY KEY,
    proposal_id        TEXT NOT NULL REFERENCES utilization_proposals (proposal_id),
    state              TEXT NOT NULL DEFAULT 'PROPOSED'
                       CHECK (state IN ('PROPOSED', 'SHADOW_ACTIVE', 'CANARY', 'PROMOTED',
                                        'REGRESSED', 'REVERTED', 'RETIRED')),
    opportunity_signature TEXT NOT NULL,
    causal_label       TEXT NOT NULL DEFAULT 'observational'
                       CHECK (causal_label IN ('observational', 'causal')),
    alpha              REAL NOT NULL DEFAULT 1 CHECK (alpha > 0),
    beta               REAL NOT NULL DEFAULT 1 CHECK (beta > 0),
    baseline_alpha     REAL NOT NULL DEFAULT 1 CHECK (baseline_alpha > 0),
    baseline_beta      REAL NOT NULL DEFAULT 1 CHECK (baseline_beta > 0),
    regime_json        TEXT NOT NULL DEFAULT '{}',
    revert_bundle_hash TEXT,
    applied_at         TEXT,
    created_at         TEXT NOT NULL,
    updated_at         TEXT NOT NULL
);
CREATE INDEX idx_interventions_state ON interventions (state);

CREATE TABLE intervention_observations (
    observation_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    intervention_id TEXT NOT NULL REFERENCES interventions (intervention_id),
    arm             TEXT NOT NULL DEFAULT 'treated' CHECK (arm IN ('treated', 'baseline')),
    successes       INTEGER NOT NULL CHECK (successes >= 0),
    failures        INTEGER NOT NULL CHECK (failures >= 0),
    alpha_after     REAL NOT NULL,
    beta_after      REAL NOT NULL,
    guardrail_ok    INTEGER NOT NULL DEFAULT 1 CHECK (guardrail_ok IN (0, 1)),
    note            TEXT,
    observed_at     TEXT NOT NULL
);
CREATE INDEX idx_observations_intervention
    ON intervention_observations (intervention_id, observation_id);

CREATE TABLE telemetry_metrics (
    metric          TEXT NOT NULL,
    scope           TEXT NOT NULL DEFAULT 'global',
    day             TEXT NOT NULL,
    value           REAL NOT NULL,
    sample_size     INTEGER NOT NULL DEFAULT 0 CHECK (sample_size >= 0),
    updated_at      TEXT NOT NULL,
    PRIMARY KEY (metric, scope, day)
);

-- Singleton row driving the agent-guided S0..S10 onboarding state machine.
CREATE TABLE onboarding_state (
    id              INTEGER PRIMARY KEY CHECK (id = 1),
    state           TEXT NOT NULL DEFAULT 'S0_BOOTSTRAP'
                    CHECK (state IN ('S0_BOOTSTRAP', 'S1_DISCOVER', 'S2_EXPORT_WIZARD',
                                     'S3_INGEST', 'S4_TIER0_REPORT', 'S5_COMPUTE_PLAN',
                                     'S6_RAG_SINK', 'S7_PILOT', 'S8_FULL_RUN', 'S9_PROMOTE',
                                     'S10_CONTINUOUS')),
    answers_json    TEXT NOT NULL DEFAULT '{}',
    history_json    TEXT NOT NULL DEFAULT '[]',
    updated_at      TEXT NOT NULL
);
