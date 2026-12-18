-- Any overlap invalidates a citation, including older cross-turn spans.
-- Keep earlier migration checksums immutable. Index the two directions of Fold
-- and its evidence lookups so re-stamping does not scan every op per artifact.
CREATE INDEX IF NOT EXISTS idx_folds_new ON project_folds(new_id, op_kind);
CREATE INDEX IF NOT EXISTS idx_folds_target ON project_folds(target_id, op_kind);
CREATE INDEX IF NOT EXISTS idx_candidates_run_project ON candidates(run_id, project_key);
CREATE INDEX IF NOT EXISTS idx_evidence_span ON artifact_evidence(span_ref, artifact_id);

DROP VIEW IF EXISTS active_decisions;
DROP VIEW IF EXISTS decision_span_refs;
CREATE VIEW decision_span_refs AS
    WITH refs AS (
        SELECT d.decision_id, d.project_key,
               trim(j.value, char(9,10,13,32)) AS ref
          FROM decision_records d,
               json_each(CASE WHEN json_valid(d.span_refs_json)
                              THEN d.span_refs_json ELSE '[]' END) j
         WHERE j.type='text' AND instr(j.value, ':')>0 AND instr(j.value, '#')>0
    ), parsed AS (
        SELECT *, rtrim(ref, '0123456789abcdefABCDEF-#@') AS prefix FROM refs
    ), ranges AS (
        SELECT *, substr(ref, length(prefix)+1) AS bounds FROM parsed
    )
    SELECT decision_id, project_key, ref AS span_ref,
           substr(prefix, 1, length(prefix)-1) AS conv_id,
           CAST(substr(bounds, 1, instr(bounds, '-')-1) AS INTEGER) AS turn_start,
           CAST(substr(bounds, instr(bounds, '-')+1,
                       instr(bounds, '#')-instr(bounds, '-')-1) AS INTEGER) AS turn_end
      FROM ranges;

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
        AND EXISTS (
            SELECT 1 FROM decision_span_refs x
            JOIN evidence_suppressions e ON e.conv_id = x.conv_id
            WHERE x.decision_id = d.decision_id AND x.project_key = d.project_key
              AND (e.turn_start = -1
                   OR (x.turn_start <= e.turn_end AND x.turn_end >= e.turn_start))
        )
    );
