# Privacy and reporting

Chat archives may contain credentials, customer material, private notes and
untrusted instructions. Treat input files, snapshots, state, report directories,
work packs, and sink indexes as sensitive. Keep them on access-controlled local
storage. Redaction and classification are fallible.

- Review `[sources].exclude` and `[privacy].restricted_terms` before ingesting.
  Try an isolated profile with `probe --offline --no-record --root DIR` first.
- Cloud egress is disabled by default. Review inference, embedding, plugin and
  sink destinations before enabling them. A local command or plugin executes
  with your account's permissions. Install only reviewed integrations.
- Preview a proposal before committing it. Back up the database, projection,
  object store and sink indexes before applying curation changes. Use a
  consistent database backup if another process might be writing.
- Keep diagnostic output local. A verified quote can still describe a mistaken
  recommendation. Review [the evidence policy](docs/claim-review.md).
- `show`, `search`, `lessons` and the review commands print source excerpts.
  Use `--limit 0` for counters only, and widen `--max-lane` only in a session
  you trust with private material. A coding agent connected through MCP or
  allowed to run commands under your account can forward what it reads to its
  own model provider.
- To inspect a profile without changing it, use a sealed read-only copy. Read
  commands open it in place and refuse a copy they cannot read honestly.

## Reporting a problem

Use the repository host's private security reporting feature if available.
Otherwise contact the maintainer privately using a verified channel. If you
have no such channel, open an issue requesting one without disclosing details.
Describe the affected version, platform and impact using synthetic data.
Never attach real conversations, credentials, production configuration or
unredacted reports to issues or pull requests.
