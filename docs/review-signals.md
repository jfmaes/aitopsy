# Review what your chats said, cited or not

The mapper reads each conversation in units and cites the facts it extracts. It can cite
one fact of a message and miss three other decisions in the same message. A long message
is only shown to it in slices, so a decision in the middle of a pasted log may never be
seen. A reply that explains a change around a code example is stored as code as a whole,
so its explanations are easy to lose. And an official web export (ChatGPT, Claude, Grok,
Gemini, Perplexity) can be fully processed and still give you nothing to search, because
an export can never claim a project.

`aitopsy review-signals` lets you, the owner, review what the frozen evidence visibly
says, one sentence or list line at a time, and tells you whether the mapper already cited
each one:

```text
aitopsy review-signals --workspace ~/projects/ledger --coverage uncited
aitopsy review-signals "timeout" --project ledger-27d18200 --run RUN --limit 0
aitopsy review-signals --project ledger-27d18200 --category decision --offset 20
aitopsy review-signals --list-sources --max-lane private
aitopsy review-signals "retry" --store chatgpt_export:0123456789ab --max-lane private
aitopsy review-signals --unassigned --list-sources --max-lane private
aitopsy review-signals --unassigned --store antigravity:0123456789ab --max-lane private
```

Every item is an **unverified, possibly obsolete source observation**. It is not a fact,
a rule, a preference, a proposal or delivered knowledge. Nothing is promoted, proposed,
written, delivered or run: the command calls no model, worker, service or MCP tool, adds
nothing to reports or knowledge stores, and opens the board and the projection read-only
(never migrated). It works right after `aitopsy plan-run`, with `mode = "none"` too.

## Scopes

| Scope | Flags | Reader lane |
|---|---|---|
| One project | `--project KEY` or `--workspace DIR` | `local_only` by default; `--max-lane` widens or narrows it |
| One web archive | `--store STORE_ID` | always private: `--max-lane private` is required |
| One native store's chats without a project | `--unassigned --store STORE_ID` | always private: `--max-lane private` is required |

- **Project** binding is exactly the one of `aitopsy lessons`, `aitopsy search` and MCP:
  unknown (`__unknown__...`), wildcard and restricted compartments are refused.
- **Web archive.** `--list-sources --max-lane private` lists the eligible archives with
  only their opaque `store_id`, `harness` (the built-in adapter) and the number of
  reviewable conversations (pinned, and permitted by their recorded store, compartment,
  ledger state and withdrawals; the review itself rechecks every version and turn): no
  title, path, workspace or name. One integer, `sources_withheld`, counts the archives
  that are not listed. `--store` takes exactly one of those ids. Aliases, compartment keys (`__unknown__:...`), bare labels, wildcards,
  plugin and unknown adapters, native stores and *mixed* archives (one of their chats
  bound to another compartment or merged with another store's chat) are refused.
  An empty or damaged member can have no project binding. It stays out of the
  review while healthy chats remain available if every recorded run accounts
  for that member as empty or unreadable and there are no events, frozen
  versions or candidates for it. A missing binding on an actual transcript
  still blocks the archive.
- **Unbound native chats** (opt-in). Some local sessions carry no project at all, for
  example Antigravity transcripts without a workspace. `--unassigned --list-sources` and
  `--unassigned --store` read only those conversations of one built-in native store;
  its bound conversations are never selected, counted or listed (review them with
  `--project`), a chat merged with another store is skipped, and a web archive is refused
  in this mode. Without `--unassigned`, `--store` refuses every native store.
- Stores are never pooled, and their results are never project knowledge, typed intent or
  a joined answer. Ordinary `aitopsy search --project __unknown__:...` and the MCP server
  keep refusing these compartments.

**A note on `--max-lane private`.** It prints private text to your terminal. A cloud
client with shell access to your files, a hosted coding agent included, is a privileged
local operator: it can run this command and read whatever it prints. Only let such a
client run it on what you would show it yourself.

## What is read

- For each conversation in scope, the **newest pinned version** (`--run RUN`: exactly the
  versions that run pinned). A revision pinned by several runs is read once. Every version
  is digest-verified and checked against its board row; live text never stands in for a
  pin. A version that fails verification is skipped and counted.
- Before anything is read, each conversation is rechecked: its recorded compartment
  (today and in the pin), its live projection rows, its ledger state in that run (proven
  duplicates, user exclusions and unparseable chats are skipped), and for a store scope its
  store, its members and the store of the snapshot the pin froze.
- Only **whole visible prose turns** of a known author are read: `human_typed`,
  `human_pasted` and `assistant`, each with the trust tier its author implies. Reasoning,
  `meta`, hidden, truncated and diff turns, tool calls and results, injected, system and
  peer-agent text, unknown roles and text that rode along with a tool block are never
  read. These are the same visibility rules as `aitopsy show SPAN --run RUN --project KEY`.
- **Prose beside code.** A turn that holds three backticks anywhere is stored as `code`,
  even when it explains a change in plain paragraphs around a fence. Such a turn first
  passes every check of this section, exactly like any other turn. Its prose is then read
  **outside** its fenced, indented and unclear code only (see below). The stored kind is
  never changed, a turn of code alone yields nothing, and the inside of a fence is never
  listed, even when it reads like prose or claims to be an operator instruction. Pins that
  runs already created are read the same way: nothing needs to be planned again.
- **Withdrawals apply to history.** The review excludes suppressed conversations,
  ranges, references and digests, including turns cited by withdrawn decisions or
  individual notes. It checks full messages for repeats in the current and frozen
  versions of a conversation and respects [withdrawals on related branches](carry-withdrawals.md#when-conversations-share-a-beginning).
  Unverified withdrawals can withhold the conversation. Restricted workspaces and
  tool paths also apply. A confidential term in a sentence withholds that sentence.
- **Lanes**: the effective lane joins the pinned and live lanes, the decision floors and
  the personal-statement rule. A turn that states something personal needs a private
  reader. The rule reads the complete turn, its code included, and once more its text with
  code and markup blanked, so a personal statement inside a fence or split by one still
  makes every sentence of the turn private. An unknown compartment is private only, and
  there a turn with personal or identity content (an email address included, even after
  ingest replaced it with a placeholder) is withheld entirely, its harmless sentences too.
- A fork's copied prefix is read once, through the conversation it was copied from.

## What one observation is

A turn is cut into exact sentences and list lines. Each excerpt is an exact substring of
the frozen turn, so a negation or condition of the same sentence is always inside it, and
its `span_ref` reopens exactly these characters. A sentence longer than 400 characters is
counted, never cut or listed; a turn longer than 2,000,000 characters is counted and not
read.

**Skipped** (not an observation): fewer than 3 words or 12 characters, headings, quoted
lines (`> ...`, someone else's words), tables, code comments, code (below), harness markup
and tags, a role label written as if another party spoke (`Assistant: ...`), raw tool calls,
command lines, shell prompts (`$ `, `% `, `C:\...>`, `user@host:~$`) and bare argument lists
(`--flag value`), fillers and openers (`Let me check ...`, `Thanks, ...`), a bare
unverified status (`All tests pass.` with no detail), an acknowledgement (`... is noted.`),
and an assistant's claim about you (`You prefer ...`).

**Code is masked before any sentence is cut**, with one rule for ordinary text and for
turns stored as code. The scan never strips or rewrites a line, so every excerpt keeps its
exact offsets:

- A *fence* opens on a line indented at most three columns whose first other characters
  are three or more backticks or tildes (a backtick opener's info string holds no
  backtick). It closes only on a line holding nothing but the *same* character, at least as
  many times, with optional spaces, tabs and the `\r` of a CRLF line around it. The closer
  is indented at least as far as the opener and at most three columns. A would-be closer
  with an info string, the other fence character, a shorter run, a quoted marker (`>`
  before the backticks) or an indented one (four columns or more) is content and keeps the
  fence open. A longer outer fence (four backticks, say) therefore hides the shorter
  fences inside it. An unclosed fence hides the rest of the turn.
- *Indented code* (four columns or more after a blank line, a heading, a rule, a table row,
  an HTML line or a fence) is hidden until a line indented less.
- *Unclear code* hides the rest of the turn from the first line whose role cannot be
  proven. Such a line is a fence marker anywhere else: in a sentence, after a quote or list
  marker, indented four columns or more outside indented code, or inside an HTML block. It
  can also be a fence line indented less than its opener, a patch header (`diff --git`,
  `--- a/`, `+++ b/`, `@@ -1 +1 @@`), or an HTML comment or tag block that holds only one
  delimiter of a fence. Whatever any reading could take for code is never offered; the
  text before that line keeps its own, unambiguous structure.
- *Markup*: HTML comments and tag blocks (an unclosed reasoning or harness tag hides the
  rest of the turn).
- A sentence that reads as a *line of source code* (a definition, import, declaration,
  assignment or whole call, a block bracket, a JSON member, `==`, `!=`, `=>`, or a `;`
  statement end after a bracket or `=`) is skipped as `code`. Inline code inside a sentence
  (`` Run `make check` before pushing. ``) stays prose.

**Withheld** (never shown, not even to a private reader): personal statements and private
biography, anything holding a secret, credential, private host or personal data (also as
an ingest placeholder such as `${API_KEY}` or `<EMAIL>`), un-negated unsafe operations
(`--no-verify`, `rm -rf`, `push --force`; "Never push --force to main" stays listable),
and restricted terms.

**Categories** come from visible wording cues only (`cue` names the rule that matched):

| Category | Typical cues |
|---|---|
| `question` | ends with a question mark |
| `correction` | "No, ...", "Actually ...", "that is wrong", "I meant"; weaker: "instead of", "rather than" |
| `decision` | "we decided", "agreed", "let's go with", "the decision is"; your own "we'll use ..." |
| `preference` | your own "I prefer/like/want", "please always/never ..." (never an assistant's) |
| `constraint` | "must", "must not", "never", "always ..." at the start, "at most", "required" |
| `reported_failure` | "X failed/crashed/doesn't work", "error:", a non-zero exit code |
| `explanation` | "because", "caused by", "the fix is", "root cause"; an assistant's proposed change |
| `reported_success` | "tests pass now", "is fixed", "works now" |
| `workflow` | "first ... then", "before/after ...ing", "step 2", "if X fails, retry ..." |
| `technical_context` | a path, flag, version, number or identifier without another cue |
| `other` | any other substantive sentence, in any language |

English cues are the most complete; French, German, Spanish, Portuguese, Italian and Dutch
have the common phrasings, and Chinese, Japanese and Korean have "decided". Other
languages are still examined and land in `other`. A reported failure or success is what
someone wrote, never a confirmed outcome (`status: reported_unverified`).

## Cited and uncited

An observation is `cited` when the verified `SpanRef` of a Map candidate covers **every
word character of its own excerpt** in the same turn. The candidate must belong to the same
run, or, without `--run`, to a run that froze the same source revision of that conversation
in the same compartment, and its digest is re-verified against the frozen text. A citation
of another sentence of the same turn, a candidate of another revision or compartment, and a
ref whose digest does not verify never count (`citations_unverified`). When a candidate
covers only part of the excerpt, it stays `uncited` with `cited_overlap: "partial"`.

Right after planning, before any worker, everything is `uncited`. `cited` only says that
the mapper pointed at these words. It never means delivered, verified or true.

## Output

`--limit 0` prints fixed integer counters and filter totals only: no text, query, id,
project key, store id or run.

| Counter | Meaning |
|---|---|
| `conversations_in_scope` | selected pinned versions (one per conversation) |
| `conversations_examined` | read and verified |
| `conversations_withdrawn` / `_excluded` / `_stale` / `_mixed` | skipped: suppressed or restricted; duplicate, user-excluded, unparseable or another source type; moved to another compartment; recorded elsewhere or merged across stores |
| `versions_unverifiable` / `versions_changed` | failed digest or binding checks / the source changed since the pin (the frozen text is read) |
| `turns_examined` | readable prose turns, those read outside their code included |
| `turns_hidden`, `turns_code`, `turns_tool`, `turns_other_author`, `turns_unknown_role`, `turns_mixed`, `turns_markup` | turns not read, by reason (`turns_code`: a patch, or a turn of code alone with nothing outside its code) |
| `turns_code_prose` | turns stored as code that were read outside their code (also in `turns_examined`) |
| `turns_code_unclear` | turns where code of unproven extent hid the rest of the turn from that line on |
| `turns_withdrawn`, `turns_copied`, `turns_oversized` | withdrawn, a fork's copied prefix, too long |
| `turns_lane` (`turns_personal`), `turns_identity` | turns with observations this reader may not see (of which personal); identity turns of an unknown compartment |
| `units_examined`, `units_repeated` | candidate sentences and lines; the same words again in one version |
| `skipped_*`, `withheld_*` | one counter per reason listed above (`withheld_withdrawn`: an exact suppressed ref); `skipped_code` and `skipped_markup` also count whole hidden lines |
| `observations`, `observations_cited`, `observations_uncited`, `observations_partial` | eligible observations and their coverage |
| `category_*` | eligible observations per category |
| `citations_verified`, `citations_unverified` | candidate refs of this scope that did or did not verify |

`matched` gives `total`, `cited`, `uncited` and per-category totals of what your query,
`--coverage` and `--category` select. Counters never depend on the query: a query only
matches eligible, visible text (case-insensitive substrings, up to 8 words).

A positive `--limit` (default 20, at most 100) prints one page of `items`. Each item has
`id`, `text` (exact, untrusted), `chars`, `author`, `category`, `cue`, `coverage`,
`cited_overlap` (uncited only), `status` (reported outcomes only), `run_id`,
`conversation`, `turn`, `at`, `harness`, `revision` (`current`, or `changed` when the source
moved on since this version), `outside_code: true` (only for an excerpt of a turn stored
as code: it lies outside every fence), `lane`, `span_ref`, `review_only: true`,
`untrusted_evidence: true` and `open`, the exact shell-quoted command that reopens it:

```text
aitopsy show 'CONV:3-3#120-184@0a1b2c3d' --run RUN --project KEY --lane local_only
```

Every listed excerpt is reopened through that very command before it is printed, and
dropped (counted in `refused_on_reopen`) when it does not reopen exactly or the output scan
would alter it. Pages are deterministic: newest conversation first, then by id, then turn
and offset order. Repeat with `--offset next_offset` until `next_offset` is absent.
`progress` says how many conversations this page read; `matched` appears once a page has
read every conversation. Nothing is stored between pages.

## Older runs

- A run planned before evidence pins existed has no pinned versions: nothing is read for
  it. `aitopsy pin-runs --dry-run` reports which earlier runs can still be pinned while
  their sources are unchanged. Live text is never read in place of a pin.
- Boards from older releases are read in place; tables they do not have yet count as
  empty (no candidates: everything is uncited; no suppression table: nothing extra is
  withdrawn).
- A conversation whose source changed after a run is read exactly as that run froze it
  (`revision: "changed"`), and `open` reopens the frozen text.
- Turns stored as code in pins that earlier runs created are read outside their code the
  same way; the pins are neither rewritten nor planned again.

## Cost

Each displayed citation must pass the same checks as `show --run`. A page
can reuse the open databases and the withdrawal index across results. The
reader checks both databases before and after each proof. If either changes,
the reader checks the citation again or refuses it. A page can therefore
return fewer items after a new withdrawal.

Conversations are read one at a time; memory is one conversation, the page and one compact
row per selected conversation, and every lookup is per conversation and indexed (never per
observation). Measured on synthetic Claude Code profiles (40 turns per conversation, every
seventh turn a 35 KB pasted message with decisions in its middle), on a RAM disk:

| Profile | `plan-run` | `--limit 0` | first page (20) | query page | page at offset 30 per conversation | peak memory |
|---|---|---|---|---|---|---|
| 100 conversations, 20.5 MiB | 28–32 s | 12.6–15.1 s | 0.55–0.84 s | 0.9 s | 3.7–4.3 s | 49 MiB |
| 400 conversations, 81.9 MiB | 111–122 s | 49–59 s | 0.57–0.94 s | 0.6–0.8 s | 13–15 s | 49 MiB |

(Ranges are three runs on a shared machine.) The peak memory of the process, imports
included, did not grow with the corpus. A full count costs roughly 0.15 s per such
conversation (about 0.7 s per MiB of transcript), a first page returns in under a second,
and a deep page costs time in proportion to its offset. On a real disk, expect the first
read of a large projection to be slower.

Code-heavy chats cost more to count, because turns stored as code are now read too. In
the profiles below, every assistant turn explains a change around two 30-line fenced code
blocks and a tilde block; the rest is as above (RAM disk, two runs):

| Profile | `plan-run` | `--limit 0` | first page (20) | page at offset 400 | observations | peak memory |
|---|---|---|---|---|---|---|
| 60 conversations, 10.0 MiB | 14 s | 6.5–6.7 s (2.0 s when code turns were skipped) | 0.14–0.16 s | 0.6 s | 5,280 (1,140 before) | 49 MiB |
| 240 conversations, 40.3 MiB | 55 s | 25.7 s (7.2 s before) | 0.15–0.16 s | 0.6 s | 21,120 (4,560 before) | 49 MiB |

Most of the added time is the personal-statement scan of each complete turn, code
included, which `aitopsy show` applies as well. Cutting a turn is linear in its length: a
6.3 MB reply holding 80,000 fences is cut in about a second (the earlier cutter grew with
the square of the number of fences and needed 5.2 s for 0.6 MB).

## Limits and false positives

- Categories are wording heuristics: "It always fails" is a failure, but some phrasing
  will be misread, and a question answered later in the chat is still listed as a
  question. Sarcasm, quotes without `>` and very long sentences are not understood.
- Sentences are split on punctuation and line breaks. Unusual abbreviations can split a
  sentence (each part still reopens exactly), and a list without punctuation is one unit
  per line.
- Fillers, openers and bare statuses are skipped by fixed patterns; some meaningful short
  lines may be skipped and some noise may be listed as `other`.
- Coverage needs every word: a candidate that quoted most of a sentence leaves it
  `uncited` (`partial`), which can list text the mapper effectively covered.
- A turn with a personal statement needs a private reader for all its sentences; in an
  unknown compartment such a turn is never shown. A bare first name or a nickname without
  any other identity cue is not recognized as identity content.
- Text the ingest already parameterized (secrets, hosts, personal data) is withheld, not
  restored.
- Code masking errs on the side of hiding. Each of these hides the rest of its turn,
  harmless prose included (`turns_code_unclear`): a fence after a list marker on the same
  line, a fence indented four columns or more (in a nested list, for example), a fence
  inside an HTML block, a quoted fence, a patch, and fence characters inside a sentence. A
  list paragraph indented four columns or more after a blank line is hidden as indented
  code.
- Source code outside any fence is recognized by fixed patterns only. Unusual code can
  still be listed, usually as `technical_context`, and an unusual sentence can be skipped
  as `code`.
- A closing tag right after a word character (`a</b>`) is not recognized, so its opening
  tag hides the rest of its line, or of the turn for a reasoning or harness tag.
- `--workspace` needs a Git worktree, exactly like `search` and `lessons`; use `--project`
  otherwise.
- `--list-sources` counts conversations from their recorded metadata only; the review
  itself may still skip one (for example a version that fails verification).
