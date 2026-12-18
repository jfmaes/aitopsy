# Perplexity export

Perplexity's self-serve export options vary by account type and region.

1. Check **Settings → Account** for a data export or data request option and request a
   copy of your threads.
2. If only per-thread export is available, export the threads you care about (Markdown)
   into one folder and zip it together with a `threads.json` index if provided.
3. Stage the archive:

   ```text
   aitopsy import-export ~/Downloads/<export>.zip --json
   ```

**Detected by:** a `perplexity` folder or name plus `threads.json` → registered under
`generic_export`, which reads normalized JSONL/Markdown transcripts.

**Privacy notes**

- Threads may include cited web sources and uploaded files; only the local staging
  snapshot is read.
- Partial exports stay visibly partial: `aitopsy` reports what was imported, it does not
  infer missing threads.
