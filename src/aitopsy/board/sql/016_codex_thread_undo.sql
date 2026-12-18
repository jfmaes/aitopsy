-- 016_codex_thread_undo: undoing what a run that never froze wrote for a thread-history chat.
--
-- codex_thread_undo: what the board recorded for a thread-history chat before a run
-- replaced it. Written right before the chat's evidence is rewritten and removed in the
-- transaction that freezes the run. A row that is still there when another run starts is
-- the trace of a run that never froze: the recorded state is put back before anything is
-- decided. body holds the board's own rows of the conversation (ids, hashes, labels and
-- times, no transcript text); turns counts the projected turns that wait in the
-- projection store.
CREATE TABLE IF NOT EXISTS codex_thread_undo (
    conv_id    TEXT PRIMARY KEY,
    store_id   TEXT NOT NULL,
    run_id     TEXT,
    turns      INTEGER NOT NULL CHECK (turns >= 0),
    body       TEXT NOT NULL,
    created_at TEXT NOT NULL
);
