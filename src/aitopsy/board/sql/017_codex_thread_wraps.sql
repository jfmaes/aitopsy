-- 017_codex_thread_wraps: every thread a blocked chat was found to hold or wrap.
--
-- A chat that competes with the thread-history owner of a thread is blocked for good
-- (codex_thread_blocks keeps one thread per chat). Its bindings may name further threads
-- later and may go away again, and a withdrawal recorded on the blocked chat at any time
-- must reach the owner of every one of them: so each pair is kept. Text-free.
CREATE TABLE IF NOT EXISTS codex_thread_wraps (
    conv_id   TEXT NOT NULL,
    thread_id TEXT NOT NULL,
    PRIMARY KEY (conv_id, thread_id)
) WITHOUT ROWID;
