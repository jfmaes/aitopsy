# Grok export

1. Sign in to your xAI / Grok account settings and look for **Data controls →
   Download your data** (menu names change between releases).
2. Download the archive when it is ready.
3. Stage it:

   ```text
   aitopsy import-export ~/Downloads/<export>.zip --json
   ```

   A bare `prod-grok-backend.json` can be imported directly as well.

**Detected by:** `prod-grok-backend.json` → adapter `grok_export`.

**Privacy notes**

- The export can include media references and account metadata; everything stays in the
  local staging snapshot.
- Grok Build / CLI sessions are separate from the web export. The `grok_build` reader
  covers them (see [local session readers](../local-session-readers.md)).
- Thinking blocks stay private, text blocks are visible and tool blocks become typed
  call records. A missing conversation id becomes `anon-<digest>`, and an id shared by
  different conversations gets a `@<digest>` suffix. Numbered export files are read as
  one group. See [web exports](../source-support.md#web-exports).
