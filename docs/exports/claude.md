# Claude.ai export

1. On claude.ai, open **Settings → Privacy → Export data**.
2. Anthropic emails a download link. Download the `.zip`.
3. Stage it:

   ```text
   aitopsy import-export ~/Downloads/<export>.zip --json
   ```

**Detected by:** `conversations.json` plus `users.json` or `projects.json` → adapter
`claude_export`.

**Privacy notes**

- Project knowledge files and attachments may be included. They stay inside the local
  staging snapshot under `<state_dir>/inbox`.
- Claude Code sessions are **not** in this export; `aitopsy probe` reads them natively
  from `~/.claude/projects`.
- Delete the original archive after import if you do not need it.
- A missing conversation id becomes `anon-<digest>`, and an id shared by different
  conversations gets a `@<digest>` suffix. Numbered files next to `users.json` or
  `projects.json` are read as one group, and a damaged file is counted by name while its
  neighbors are still read. See [web exports](../source-support.md#web-exports).
