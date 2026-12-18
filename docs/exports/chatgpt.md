# ChatGPT export

1. In ChatGPT, open **Settings → Data controls → Export data** and confirm.
2. OpenAI emails a download link (it expires after about 24 hours). Download the `.zip`.
3. Stage it:

   ```text
   aitopsy import-export ~/Downloads/<export>.zip --json
   ```

**Detected by:** `conversations.json` plus `chat.html`, `message_feedback.json`, or
`shared_conversations.json` → adapter `chatgpt_export`.

**Privacy notes**

- The archive holds your full history, including uploaded-file references, custom
  instructions, and account metadata. `aitopsy` stages it locally under
  `<state_dir>/inbox` and never uploads it.
- Messages are parameterized (keys → `${API_KEY}`, hosts → `<HOST>`) before any
  configured cloud egress; personal content routes to the private lane.
- After import you may delete the original `.zip`; the staged snapshot is content-addressed.
- Hidden `analysis`-channel messages and `thoughts` content stay private. A missing
  conversation id becomes `anon-<digest>`, and an id shared by different conversations
  gets a `@<digest>` suffix. A base `conversations.json` and its numbered parts are read
  as one group. See [web exports](../source-support.md#web-exports).
