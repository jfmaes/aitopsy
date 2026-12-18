# Gemini Apps export (Google Takeout)

1. Open Google Takeout and click **Deselect all**.
2. Select **My Activity**, then **All activity data included → Gemini Apps** only.
3. Under **Multiple formats**, set activity records to **JSON** (HTML also works but is
   less precise).
4. Create the export and download the `.zip` (or `.tgz`).
5. Stage it:

   ```text
   aitopsy import-export ~/Downloads/takeout-<id>.zip --json
   ```

**Detected by:** `Gemini Apps/MyActivity.json` (or `.html`) → registered under
`generic_export` until a dedicated Gemini adapter ships; unsupported layouts stay
visible as `DETECTED_UNSUPPORTED` instead of being dropped.

**Privacy notes**

- Takeout can bundle unrelated Google data if you leave other products selected; export
  only Gemini Apps activity.
- Gemini CLI sessions are separate and read natively from `~/.gemini`.
