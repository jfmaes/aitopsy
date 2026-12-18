-- 011_canonical_scope_and_owner: exact project scope and destination ownership for
-- federated canonical documents. Additive only: earlier tables, views and migrations are
-- untouched, and existing rows are never backfilled (a row synced before 011 keeps NULLs
-- and is treated as legacy until the next `aitopsy federate-specs` records its scope).
--
-- * project_key: the exact compartment of the source checkout
--   (project_key_for_path of its Git top level). NULL means legacy or not inside a
--   checkout; project-scoped search never serves such a row.
-- * workspace: the checkout top level the document was read from (local state only),
--   so `aitopsy show canonical:...` can reopen the committed blob and verify its hash.
-- * route_id / sink_kind / destination / destination_fp: the owning destination of the
--   synced copy. route_id is NULL for the sole default [sink]; destination is the resolved
--   path of a built-in local store (NULL for remote connectors); destination_fp hashes the
--   sink family with that path (or the remote address and space). A purge or re-route acts
--   only on this exact owner: a local store is addressed by its recorded path, and a
--   remote owner whose configured address changed is refused rather than guessed.
-- * content_hash: the local sink's receipt hash of the stored document (NULL for remote
--   connectors), so local search serves only the exact synced copy.
ALTER TABLE canonical_docs ADD COLUMN project_key TEXT;
ALTER TABLE canonical_docs ADD COLUMN workspace TEXT;
ALTER TABLE canonical_docs ADD COLUMN route_id TEXT;
ALTER TABLE canonical_docs ADD COLUMN sink_kind TEXT;
ALTER TABLE canonical_docs ADD COLUMN destination TEXT;
ALTER TABLE canonical_docs ADD COLUMN destination_fp TEXT
    CHECK (destination_fp IS NULL OR length(destination_fp) = 64);
ALTER TABLE canonical_docs ADD COLUMN content_hash TEXT
    CHECK (content_hash IS NULL OR length(content_hash) = 64);
CREATE INDEX IF NOT EXISTS ix_canonical_docs_project ON canonical_docs (project_key, status);
