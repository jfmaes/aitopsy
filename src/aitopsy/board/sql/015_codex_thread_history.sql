-- 015_codex_thread_history: who owns a Codex thread, and how each of its chats was settled.
--
-- Codex can hold one thread in several stores: a rollout file, the thread-history
-- database, a prompt log, and a wrapper chat of another harness. Only one of them may be
-- evidence, for the life of the board (aitopsy.pipeline.codex_binding). Text-free: ids,
-- hashes, bounded reasons and times only.
--
-- codex_thread_claims: one row per provider thread id (case-folded), written once and
-- never changed (the triggers refuse it). owner is "history" with the one raw
-- thread-history chat that may be read, or "other" when a rollout, a wrapper or recorded
-- evidence holds the thread, so no thread-history chat of it is ever read.
CREATE TABLE IF NOT EXISTS codex_thread_claims (
    thread_id     TEXT PRIMARY KEY,
    owner         TEXT NOT NULL CHECK (owner IN ('history', 'other')),
    owner_conv_id TEXT,
    claimed_at    TEXT NOT NULL,
    CHECK ((owner = 'history') = (owner_conv_id IS NOT NULL))
);
CREATE TRIGGER IF NOT EXISTS codex_thread_claims_no_update
    BEFORE UPDATE ON codex_thread_claims
BEGIN
    SELECT RAISE(ABORT, 'codex_thread_claims rows are immutable');
END;
CREATE TRIGGER IF NOT EXISTS codex_thread_claims_no_delete
    BEFORE DELETE ON codex_thread_claims
BEGIN
    SELECT RAISE(ABORT, 'codex_thread_claims rows are immutable');
END;
-- An insert for a thread that already has its row does nothing, whatever conflict clause
-- the statement carries: "INSERT OR REPLACE" would otherwise delete the row without
-- firing the delete trigger.
CREATE TRIGGER IF NOT EXISTS codex_thread_claims_no_second
    BEFORE INSERT ON codex_thread_claims
    WHEN EXISTS (SELECT 1 FROM codex_thread_claims WHERE thread_id = NEW.thread_id)
BEGIN
    SELECT RAISE(IGNORE);
END;

-- codex_thread_blocks: raw chats that compete with the owner of a thread (a rollout or a
-- wrapper that turned up after a thread-history chat was read, or a thread-history chat
-- whose competitor carried a withdrawal). A blocked chat is never read again, whatever its
-- bindings later say. withdrawn = 1: its recorded evidence carried a withdrawal when it
-- was blocked, so the owner of every thread it is ever found to wrap is blocked with it.
CREATE TABLE IF NOT EXISTS codex_thread_blocks (
    conv_id    TEXT PRIMARY KEY,
    thread_id  TEXT NOT NULL,
    reason     TEXT NOT NULL,
    blocked_at TEXT NOT NULL,
    withdrawn  INTEGER NOT NULL DEFAULT 0 CHECK (withdrawn IN (0, 1))
);

-- codex_prompt_claims: a prompt the prompt log and the thread-history database both hold
-- for one session is read from one of them only: the store that recorded it first.
CREATE TABLE IF NOT EXISTS codex_prompt_claims (
    thread_id   TEXT NOT NULL,
    prompt_hash TEXT NOT NULL,
    owner       TEXT NOT NULL CHECK (owner IN ('history', 'prompt_log')),
    claimed_at  TEXT NOT NULL,
    PRIMARY KEY (thread_id, prompt_hash)
) WITHOUT ROWID;

-- codex_thread_receipts: how a chat this rule decides on was last settled (read, empty,
-- withheld or failed), by which run, the fingerprint of the facts that decided it, and the
-- store digest of its items. Written in the transaction that freezes the run. A receipt
-- proves nothing by itself: it counts only while its run is frozen or later and neither
-- abandoned nor failed, and an incremental run settles the chat again when the receipt is
-- missing, when either value differs, or when a "read" receipt has no matching evidence.
-- evidence is the digest of the conversation the board recorded for the chat when the run
-- froze (empty when it recorded none), whatever the settlement: what an interrupted later
-- run wrote in its place is not what was settled. One row per chat and run, so the
-- receipt of a run that is later given up never erases what an earlier run froze.
CREATE TABLE IF NOT EXISTS codex_thread_receipts (
    conv_id     TEXT NOT NULL,
    store_id    TEXT NOT NULL,
    settlement  TEXT NOT NULL CHECK (settlement IN ('read', 'empty', 'withheld', 'failed')),
    outcome     TEXT NOT NULL,
    chat_digest TEXT NOT NULL DEFAULT '',
    evidence    TEXT NOT NULL DEFAULT '',
    run_id      TEXT NOT NULL,
    updated_at  TEXT NOT NULL,
    PRIMARY KEY (conv_id, run_id)
);
CREATE INDEX IF NOT EXISTS idx_codex_thread_receipts_store
    ON codex_thread_receipts(store_id);

-- codex_thread_state: one-time steps that finished (the recorded wrapper links of an
-- older board were read; a claim row alone never proves that), and what is outstanding:
-- one "links_unread:<store>" row per store whose wrapper links could not be read, kept
-- until they are.
CREATE TABLE IF NOT EXISTS codex_thread_state (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
) WITHOUT ROWID;
