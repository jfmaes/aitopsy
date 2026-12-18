# Review the requests you keep repeating

The message you send most often is usually the clearest sign of a workflow worth writing
down. aitopsy deliberately gives repetition no authority: when the same standalone user
message appears in five or more sessions, the cross-session backstop records it as
`human_pasted` (review tier), so it can never become a rule, a skill or a raw `search`
hit by frequency alone. That protects authority, but it also hides your most frequent
requests from you.

`aitopsy review-repeats` gives them back for review only:

```text
aitopsy review-repeats --list-projects
aitopsy review-repeats --workspace ~/projects/catalog
aitopsy review-repeats "pytest" --project catalog-27d18200 --run RUN --limit 5
aitopsy review-repeats --project catalog-27d18200 --max-lane private --offset 10
```

It works right after `aitopsy plan-run` (with `mode = "none"` too) and on older runs that
have pinned versions. It calls no model, worker, service or MCP tool, runs nothing it
finds, creates no proposal, index or target file, and writes nothing: the board and the
projection are opened read-only and never migrated.

## Binding and scope

The command is bound exactly like `aitopsy lessons` and `aitopsy search`:

- `--workspace DIR` derives the project key from the Git worktree that contains `DIR`;
  `--project KEY` names it directly; both must agree when you give both. Unknown,
  wildcard and restricted compartments are refused.
- The reader lane defaults to `local_only`. `--max-lane private` is needed for requests
  whose conversations are private. Cloud output also needs
  `[privacy].allow_cloud_egress`.
- By default the newest pinned version of each conversation is read. `--run ID` reads
  exactly that run's pinned versions instead. Live text is never read in place of a pin.
- The optional `QUERY` keeps groups whose message contains every word (case-insensitive
  substring match). It is never echoed back, and no counter depends on it.
- Groups come in pages (`--limit`, default 10, at most 50; `--offset`). Repeat with the
  returned `next_offset` until it is `null`. The order is deterministic: most independent
  conversations first, then the most recent, then the group id.

## What is listed

A group is one exact user message that appears in at least **3 independent
conversations** of the bound project **within one effective lane**. Evidence is never
pooled across projects or lanes: two `local_only` and two `private` conversations are not
a group of four, and a private reader may see the same message as two groups (one per
lane, each with its own `id` and `lane`).

- **Exact text only.** Case, numbers, option values, word order, whitespace and negations
  all make a different message. No similarity, stemming or clustering is ever used.
- **Whole visible user turns.** Only a complete `human_typed` or `human_pasted` text turn
  counts, from a named first-party local harness store (Claude Code, Codex, Antigravity,
  T3 Code, OpenCode, Cursor, VS Code chat, Gemini CLI, Aider). Web exports, plugins,
  unknown compartments, proven duplicate or user-excluded chats, text that rode along with
  a tool result in one message, reasoning, `meta`, hidden, truncated and injected text
  never count.
- **Plain technical requests.** At least 4 words and 20 characters, at most 1,200
  characters, and something technical to act on (a path, flag, version or identifier, or
  a software-work word such as tests, build or migration). Never listed, not even for a
  private reader: personal statements, anything that held a secret, a private host or
  personal data (the ingest placeholders such as `${API_KEY}`, `<HOST>` and `<EMAIL>`
  included), commands and pasted command payloads (code fences, prompt lines, chaining,
  a message that starts with a program), harness markup and slash commands, instruction
  overrides, and un-negated bypass or destructive operations. "Never push --force to
  main" is a safety preference and stays listable.

### Independent conversations

`independent_sessions` counts independent evidence. Copies count once in these cases.

- one conversation counts once, however often the message appears in it
  (`occurrences` still shows every turn);
- a fork's copied prefix counts once with the conversation it was copied from: a kept
  fork records `{of, shared_turns}` and its leading turns are a copy while they carry the
  owner's timestamps and authors (or no timestamps at all);
- the same message at the same instant in two conversations is one act sent twice;
- the same words typed again at another time are separate support.

A count is never proof of independent human intent: it only says how many conversations
hold the message.

## Reading a group

```json
{
  "id": "rr_00d8f1c38f44cba0",
  "review_only": true,
  "independent_sessions": 6,
  "conversations": 6,
  "occurrences": 6,
  "example": {"text": "Validate every product description in src/catalog.py ...",
              "complete": true, "chars": 112, "untrusted_evidence": true},
  "authors": {"human_pasted": 6},
  "harnesses": ["antigravity", "claude_code", "codex"],
  "lane": "local_only",
  "first_at": "2026-03-06T10:00:03Z",
  "last_at": "2026-03-06T10:05:03Z",
  "evidence": [{"span_ref": "...", "run_id": "...", "conversation": "...", "turn": 3,
                "author": "human_pasted", "at": "...", "harness": "antigravity",
                "revision": "current",
                "open": "aitopsy show SPAN --run RUN --project KEY --lane local_only"}],
  "open": "aitopsy show SPAN --run RUN --project KEY --lane local_only"
}
```

- `example` is untrusted evidence: the message exactly as received. Over 280 characters
  it is an exact prefix ending on a sentence or word (`complete: false`); `open` reopens
  the whole turn.
- `evidence` lists up to 3 exact SpanRefs of the whole turn, newest first and one per
  independent conversation (an original before a fork's copy). Each one was reopened
  through `aitopsy show SPAN --run RUN --project KEY --lane LANE` before it was printed.
  `revision: "changed"` means the source moved on after that version was pinned; `open`
  still reopens exactly the frozen version.
- No field is a skill, a rule, a preference, a proposal or a suggested action.

### Keeping one

Reopen the cited requests, decide what you actually meant, and write the confirmed
preference into your project instructions (for example `AGENTS.md`) yourself. aitopsy
never turns a group into anything and never changes the Map, authority or trust of the
cited turns.

## Withdrawal and lanes

Every call groups and counts only what is permitted at that moment, with the same guard
as `aitopsy show --run`, and is stricter where it can be:

- Suppressions apply to live messages and historical pins. The review excludes
  exact references or digests, overlapping ranges, whole conversations and
  turns cited by suppressed decisions or individual notes. Full messages that
  repeat a withdrawn turn in that conversation also stay out, including repeats
  in an earlier frozen version. See [shared beginnings](carry-withdrawals.md#when-conversations-share-a-beginning)
  for withdrawals on related branches.
- a restricted workspace or project is never read;
- the effective lane is the strictest of the pinned lane, the current live lane and the
  decision floors; a request that recurs only with private conversations is counted in
  `groups_need_private_reader` and needs `--max-lane private`;
- a conversation whose live rows or board row moved to another project, whose run is
  missing or whose live event changed author is a stale binding and is skipped.

## Counters and hints

`counts` cover the whole scope and never depend on the query:

| Counter | Meaning |
| --- | --- |
| `conversations_pinned` | conversation versions in scope |
| `conversations_verified` | versions read and digest-verified for candidate messages |
| `groups` / `conversations_in_groups` | listed groups before the query, and their conversations |
| `groups_need_private_reader` | messages that reach 3 independent conversations only with private ones |
| `texts_withheld` | recurring messages the content rules withhold (one coarse count, no reasons) |
| `occurrences_withdrawn` | occurrences of listable messages that are suppressed or restricted |
| `occurrences_excluded` | occurrences from untrusted or excluded sources, stale bindings, or hidden, mixed or ambiguous transport |
| `occurrences_historical` | counted occurrences from versions whose source changed since |
| `versions_unverifiable` | pinned versions that failed digest or binding verification |
| `evidence_refused` | cited refs `show --run` did not reopen (dropped with their support) |

With no pinned version for the project, the hints explain how to check the key and that
`aitopsy plan-run` pins versions while the sources are still on disk
(`aitopsy pin-runs --dry-run` reports which earlier runs could still be pinned).

## Older runs

Pinned versions from older builds are read in place, never migrated, and every cited ref
reopens with `aitopsy show --run`. One difference is frozen into them: builds up to
0.1.0 recorded a standalone message seen in five or more sessions as `harness_injected`,
not `human_pasted`. Such a version keeps that attribution, so the message is not listed
from it (re-attributing frozen evidence would change its authority). Requests seen in
three or four sessions were recorded as typed and are listed. To review the frequent ones,
plan a new run while the sources are still on disk and read its pins.

## Limits and cost

- Two read-only SQL statements work on text digests only. The selected pins are passed as
  one JSON array. First SQLite groups the user-text digests with its own bounded sorter
  and returns one row per digest found in 3 or more versions; one sample of that text,
  checked against its SHA-256 digest, is judged once by the content rules. Then only the
  occurrences of permitted messages are read: messages that do not recur, and withheld
  ones however frequent, never reach Python and use no budget.
- Each pinned version is digest-verified when it is first read; the shared verification
  memo is cleared every 64 versions, so memory does not grow with the archive. A message's
  text is re-read only when its group is listed.
- At most 100,000 permitted recurring messages and 200,000 of their occurrences are
  examined per call. Past either bound the reply says `truncated: ["texts"]` or
  `truncated: ["occurrences"]`: the scan stops at a message boundary (in digest order), so
  every listed group is complete, and the remainder is not listed. Narrow the scope with
  `--run`.
- Every citation must pass the checks in `show --run` (up to three per
  listed group). The reader reuses the withdrawal index across results,
  checks both databases on each call and discards saved checks when either
  database changes.

Measured on generated sessions (Linux, the test sandbox's RAM disk, one fresh process per
call; peak RSS includes about 43 MiB of interpreter and imports):

| Sessions | Turns | Occurrences of recurring requests | Time | Peak RSS |
| --- | --- | --- | --- | --- |
| 300 | 4,200 | 600 | 0.7 s | 47 MiB |
| 1,000 | 14,000 | 2,000 | 1.1 s | 49 MiB |
| 3,000 | 42,000 | 6,000 | 2.6 s | 53 MiB |
| 3,000 | 82,900 | about 26,000 | 6.2 s | 63 MiB |

Time grows linearly with the user turns of the selected versions and the occurrences of
recurring requests; there is no pairwise comparison anywhere.
