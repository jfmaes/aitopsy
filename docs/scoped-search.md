# Scoped search and citations

`aitopsy search` answers questions about one project from what aitopsy has already
delivered on this machine, and every answer carries a citation you can reopen and verify.
The same engine serves the MCP tool `aitopsy_search_local`.

Search is read-only. It never creates, migrates or writes the board, the evidence
projection or a knowledge base, and it never contacts a network service.

## Find your project key

A project key is the checkout's directory name plus a hash of its full path, for example
`alpha-2107c5b8`. Two checkouts that share a directory name get different keys.

```bash
# Derive the key from the Git checkout that contains a directory (recommended)
aitopsy search "pool timeout" --workspace ~/projects/alpha

# List every key this board knows, with counts and no content
aitopsy search --list-projects

# Then name a key directly
aitopsy search "pool timeout" --project alpha-2107c5b8
```

`--workspace` uses the same rule as `aitopsy mcp serve --workspace`: the top level of the
enclosing Git worktree. When you pass both `--project` and `--workspace`, they must agree.
A bare directory name such as `--project alpha` matches nothing.

### Only the projects you can open something in

A large thread store leaves many keys behind that hold only a title, an index entry or
withdrawn text. `--with-evidence` lists only the projects in which you, at the chosen lane,
can open something:

```bash
aitopsy search --list-projects --with-evidence                     # local_only reader
aitopsy search --list-projects --with-evidence --max-lane private  # includes private material
```

The list has the usual shape, but the counts mean what you can open at that lane:

- `conversations`: conversations with at least one turn that search can show as raw chat:
  trusted typed prose of the project that is not suppressed, restricted, hidden or above
  your lane (decision and configured bucket floors included; a personal statement needs
  `--max-lane private`).
- `knowledge`: current notes with a delivery receipt, held by a configured local store,
  that your lane and today's withdrawals allow. This is the number of `--browse`
  positions; `--browse` still proves each copy and can list fewer.
- `canonical_docs`: synced reviewed documents at your lane whose owner is a configured
  local store.

A project with only one of these is listed. Suppressed, restricted, unbound or hidden-only
conversations never put a key on the list, and a reader below a conversation's lane does
not see its key. `--max-lane cloud` needs `[privacy].allow_cloud_egress = true`. Without
`--with-evidence`, `--list-projects` behaves as before: every key the board knows
(restricted and unknown compartments excepted), with raw counts.

## Read the results

```bash
aitopsy search "pool timeout" --workspace ~/projects/alpha --json
```

Each result identifies one of three sources. Search ranks reviewed documents
and compiled notes by relevance, then lists raw chat turns.

1. **`canonical`**: reviewed documents from a Git checkout, federated with
   `aitopsy federate-specs`. The `citation` field gives the path, the commit and the
   blob SHA-256.
2. **`kb`**: compiled knowledge that the last `aitopsy sync` delivered. `citations`
   lists the supporting SpanRefs and `authority` shows the provenance tier, for example
   `human_verified`.
3. **`projection`**: raw typed chat turns. These are leads to review and never count as
   answers. Each turn has a `status`:
   - `current`: an active decision cites it.
   - `unreviewed`: no decision cites it.
   - `historical` applies when only superseded decisions or summaries retired by a
     replacement cite it. These turns come last. A separate active decision that
     still cites the turn keeps it current.

An extraction worker can submit a summary with its own decision ID. If an update
retires that summary along with a decision it described, the report also withholds
the summary. The earlier records remain available for replay.

For search and browse, display `view` first. For a delivered note it starts with
an authorized excerpt or instructions to open the citation. The generated summary
follows under a review aid label. Read the original speaker's words before acting
on the summary. A team can choose a tool and later undo that decision.

In structured results, `original.span_ref` identifies the displayed passage.
When `original.text` is null, use the offered citation and check the frozen
version with `show --run` where available. A note can have several citations.
Check the others for context. `original.truncated` flags a shortened quote.
`snippet_truncated` flags a shortened preview. Each `snippet` keeps its
opening evidence tier or raw turn status.

The `review_aid` field identifies machine interpretations, including the
title and categories. A current record can describe an old decision, a proposal
or an assistant's unconfirmed answer. Verifying a citation establishes the
wording at the time. It cannot certify the summary or the current state of a project.

### Find the reply to a question you asked

If you remember the exact question, try it with the private reader.

```bash
aitopsy search "Which queue handles the overnight refund batch?" --project alpha-2107c5b8 --max-lane private
```

An eligible reply might use entirely different words, such as a file name or
an internal queue identifier. Search can include up to four current delivered
notes citing the assistant turn immediately after your question. These results
follow the leading matches that cover at least half the informative search words.
The same feature works in `aitopsy_search_local` with a private binding.

Look for `"match": "next_reply"` and the reply label. The label tells you which
turn followed the question. The assistant may have misunderstood it or given a
wrong answer. The note keeps its original authority and its own citations.
A note already among the leading matches appears once with its usual label.

Copy the question exactly, including case, punctuation and the question mark.
Surrounding spaces are ignored. A specific question that is the only question in
a longer plain-text turn can also match. It must come from a trusted typed turn
in the selected project. Pasted prompts, web exports, personal statements and
turns separated by a tool call are ineligible. Search checks the question and
reply against the live index and the frozen evidence. A withdrawal anywhere
in the conversation disables this extra lookup. A search for words in a
separately supported note can still find it. Appending a later exchange keeps
the original pair intact. Editing just the question cannot attach a new
question to an older note.

The lookup examines up to 32 possible question turns, 64 citation rows per
reply and six frozen versions per note. It verifies at most eight candidate
notes. The `next_reply` truncation hint means there may be more matching material.

### How words match

Words are runs of letters, digits and combining marks, matched without case or Latin
accents. Punctuation inside identifiers and paths separates words, so
`item rollover`, `item_rollover` and `src/item_rollover.py` all find a note that
mentions `src/item_rollover.py`, `cafe` finds `Café`, and a non-ASCII word such as
`注文確認` matches the same way in the Markdown vault and in a SQLite knowledge base.
Common English words (`the`, `what`, `is`, ...) are ignored unless the query has nothing
else.

### How answers are ranked

Answers that cover at least half as many query words as the best answer form the first
band. Within a band:

1. reviewed canonical documents come before chat knowledge, so a canonical document
   keeps precedence over a chat guess that matches about as well;
2. then documents that contain more of the query words;
3. then documents with more of them **on one line**, so an exact statement beats a broad
   summary whose matches are scattered over several sections;
4. then documents where the words appear next to each other in query order;
5. then atomic decisions before `memory_map` summaries;
6. then the stronger displayed tier, then BM25 relevance, then a stable id order.

### Pages and bounds

```bash
aitopsy search "lookup table" --project alpha-2107c5b8 --limit 5
aitopsy search "lookup table" --project alpha-2107c5b8 --limit 5 --offset 5
```

When more results exist, pass `next_offset` as `--offset` to the CLI or as `offset` to
`aitopsy_search_local`. The same query on the same state returns the same pages.
Each query examines up to 200,000 knowledge documents and ranks up to 5,000 matches.
It verifies candidates through the requested page with room for 200 more attempts
if some copies fail verification. Deeper pages therefore take longer. The raw chat
search scans up to 500 matching turns. Narrow the query if `truncated` lists a limit.

MCP replies have a 64 KiB limit. When repeating the complete page as text
would exceed that limit, `structuredContent` keeps every field and the text
copy keeps each result's `view`, `authority`, `status` and `span_ref`, along
with the page counts and continuation offset. If a page still exceeds the
limit, the server returns `unavailable`. Retry with a smaller `limit`.

Use `show` to check a citation against its source.

```bash
aitopsy show 'claude_code-8a6c3d18ee83a43b:0-0#0-130@f98c3e2d'   # chat evidence
aitopsy show 'canonical:alpha/GUIDE.md@3b1f0c9a51d2e7f4'        # canonical document
```

`show` can reopen the exact cited excerpt from a visible tool result, including a failed
check. Raw tool output and command arguments stay out of MCP context. The command
refuses reasoning, `meta`, hidden or truncated turns (`evidence.hidden`) and shows
a personal statement only to a `private` reader (`lane.personal`). Without `--lane`,
`show` reads as `private` because you are the owner of the data on this machine.

When a live citation fails with `evidence.unverified` (exit 4), check that
the board and projection came from the same backup. A damaged digest or
an interrupted import can cause this refusal. Reimport the affected source
and try again. A verified run pin can still open the earlier text with
`show SPAN --run RUN --project KEY` if current access and withdrawal rules
allow it.

A canonical citation reopens the committed blob and checks its hash, so uncommitted edits
in your working tree never appear under a committed citation. If the document changed
since you searched, `show` exits with code 4; search again to get the new citation.

## When a question finds nothing

Search matches words from the project. If “Who authorizes shipments?”
misses a note about approving parcels, try the words you remember from
the conversation. Try a singular or plural form too. If you remember
`src/shipping.py`, add `shipping` to the query or try it on its own.
The filename helps when the cited note mentions it. Open the citation to
confirm that the person, event and date match what you meant.

## Browse current knowledge without a query

You rarely remember the exact words of a note. `--browse` lists one project's current chat
knowledge without a query, most recently updated first, optionally narrowed by the
compiled kind and the recorded bucket:

```bash
# What does this project know? Newest first, ten at a time
aitopsy search --browse --workspace ~/projects/alpha

# A workflow you used here, when all you remember is the project
aitopsy search --browse --workspace ~/projects/alpha --kind workflow

# An operations rule (both filters must hold)
aitopsy search --browse --project alpha-2107c5b8 --kind rule --bucket infra_ops

# Everything filed under infra_ops, whatever its kind
aitopsy search --browse --project alpha-2107c5b8 --bucket infra_ops

# How much is there, by kind and bucket? Counts only
aitopsy search --browse --project alpha-2107c5b8 --limit 0
```

`--kind` takes a compiled kind: `knowledge_doc`, `skill`, `workflow`, `hook`, `rule`,
`prompt_template`, `memory_map` or `config_patch`. A stated preference is compiled as
`memory_map`. The filter never changes a note's `authority`: a note drawn from an
assistant's message stays `chat_extract`. `--bucket` takes a bucket from
`[privacy].buckets`; notes compiled before buckets were recorded have `"bucket": null`
and match no bucket filter. An unknown kind, a bucket that is not configured, a query,
`--list-projects`, or a missing or conflicting `--project`/`--workspace` is refused with
exit code 2, and `--max-lane cloud` needs `[privacy].allow_cloud_egress = true` (exit
code 6 otherwise).

Browsing shows the same answers as search, with the same checks: only verified, current,
delivered chat knowledge of the bound project at your lane, at its honest tier, cited by
its SpanRefs and `citation_runs`. Each result also carries the note's `bucket`. Raw chat,
canonical documents, historical answers, edited or outdated copies, pending deliveries and
anything withdrawn or restricted are never listed. A withdrawal applies to the next page.

### Positions, not result counts

Pages are numbered by *position*. Every current, receipt-backed note in a configured local
store that the board allows at your lane holds one position, in browse order. A page
verifies notes from `--offset` until it is full and returns `next_offset`, the position of
the first note it did not examine. A note that fails verification (an edited or outdated
local copy, for example) is skipped and reported in `hints`, so a page can hold fewer than
`--limit` results and the position can advance by more than the number of results. Pass `next_offset` back unchanged
until it is absent: each note is examined once, so pages neither repeat nor skip an answer
while nothing changes. If you sync, suppress or change the configuration in between, start
again from `--offset 0`. Notes withheld from you by lane, scope, withdrawal, restriction,
expiry or supersession never hold a position, so positions reveal nothing about them.

A page verifies at most `--limit` plus 200 notes. If it stops before it is full,
`truncated` lists `verify` and `next_offset` continues exactly where it stopped. There is
no other depth limit. Reaching position *P* first screens the *P* earlier notes on the
board, which is cheap but grows with depth. Use `--kind`/`--bucket` to narrow a long list.

`--limit 0` verifies every note and returns only `total`, counts per `kinds`, per
`buckets`, `unlabeled` (no recorded bucket) and per kind and bucket (`groups`). It has no
project key, titles, excerpts, references, ids or counts of withheld notes, and it counts
exactly what the pages would list.

## Lanes

The CLI shows `local_only` results by default. Private knowledge needs
`--max-lane private`. `--max-lane cloud` limits output to cloud-lane material and, as
over MCP, requires `[privacy].allow_cloud_egress = true`. The MCP server's default lane
is unchanged (`cloud`).

A raw chat turn is judged at its *effective* lane: the stricter of its own lane and the
floor of every decision that cites it, including configured bucket floors. A turn that
backs private knowledge therefore needs a private reader.

## What search never returns

- Evidence an operator suppressed with `aitopsy suppress`, whether a whole conversation,
  a turn range or a decision or artifact. Suppression takes effect on the next request,
  even in an MCP server that is already running. Spans in a partially suppressed
  conversation open without surrounding context. There is no bypass flag.
- Raw messages containing a passage cited by a withdrawn decision or individual
  note. This includes whole-message repeats in the same conversation. If a
  single message contains two separate sentences, a citation of the untouched
  sentence can still open with `show` or `show --run`. A citation that includes
  any part of the withdrawn sentence stays closed. In these conversations
  `aitopsy_open_span` limits the central text to the verified excerpt and marks
  a shortened turn as `truncated`.
- Conversations or projects that the current restricted terms name.
- Anything from another project, including a checkout with the same directory name.
- Knowledge that has been compiled but not yet synced, and an old copy that a pending
  withdrawal or a newer version has replaced. Run `aitopsy sync` and search again.
- Knowledge-base copies that differ from what the board delivered: an edited vault note
  or frontmatter, a note copied over another one, or an altered SQLite row. This holds
  even when the vault's `.aitopsy/index.json` was rewritten to agree with the edit (by
  hand or by an index rebuild): the board's receipt and the delivered content decide, not
  the editable index. The hint reports such copies as `edited`; re-sync or restore them.
- Files in the vault that aitopsy did not write, and index entries that point outside
  the vault. Search reads only the notes of the answers it is verifying.
- Compiled knowledge, including memory-map rollups, whose own evidence is cited only by
  superseded decisions.
- Raw reasoning (`thinking`), `meta` and hidden records, and input that a source marked
  as truncated, in search, `aitopsy_open_span` (as the span or as context) and
  `aitopsy show`.
- A personal statement or denial (for example "I never co-founded ..."), unless the
  reader is `private`. This applies to raw chat before any decision cites it, and to
  context around another span. An assistant's claim about you is never offered as
  context.

A knowledge note stamped by an earlier release with a stronger tier than its evidence
supports (for example a paraphrase labeled `human_verified`) is shown at its verified
tier: the title, headings, provenance lines and `authority` all say so, and the result
carries `"label_regraded": true`. `aitopsy re-envelope` refreshes the stored copies.

If the vault index is lost, unedited notes stay searchable at their default paths and
the hint says the index is missing; edited notes stay withheld.

Suppressions, decisions, policy and knowledge-base contents are re-read for every query.
A running `aitopsy mcp serve` re-reads `config.toml` when the file changes (restricted
terms, bucket floors, cloud egress and configured local stores); its project and lane
binding never change. If the new file does not load, every call answers `unavailable`
until it does.

## How large vaults stay fast

Search never walks the vault. It finds candidate answers in the board itself: the
current text of every delivered, in-scope knowledge document, filtered on whole query
words in one pass. It ranks every match, then verifies candidates in rank order only
until the page is full. Verification reopens just that candidate's note or SQLite row
and proves it against the board: the receipt of the latest delivery, the delivered
envelope (re-hashed from its immutable payload), the current artifact, the delivery
support review, suppressions, liveness and decision status. A canonical note is proven by
re-rendering its committed source blob and comparing title and body.

## Canonical documents

Federation works with the sole default sink (the built-in Markdown vault or SQLite
knowledge base) and with `[[sink.routes]]`. The manifest defaults to `federation.toml`
next to your `config.toml`; `--manifest PATH` names another one:

```bash
aitopsy federate-specs --dry-run         # plan only: no sink is contacted, nothing is written
aitopsy federate-specs
aitopsy federate-specs --purge-missing   # also remove documents that left the manifest
```

Each synced copy records its exact project key and its owner: the route, the sink kind
and the resolved store path (or the remote address and space). Re-routing and purging
act only on that owner.

- If you point a local route at a new path, the next run removes the copy from the old
  store at its recorded path, then writes the new one.
- If a write fails after the old copy was removed, the document is marked `PENDING`,
  not synced. The next run writes it again.
- A copy you edited by hand is never removed.
- If two checkouts with the same directory name produce the same document key, the
  second is skipped as `doc_key_conflict` and `--purge-missing` is held.

When the owner cannot be proven, the document is reported as `purge_unroutable` with
one of these reasons, and nothing is written:

| Reason | Meaning and fix |
| --- | --- |
| `destination_changed` | A remote route's address changed. Restore the old address, run `federate-specs` to move the copy, then change it. |
| `owner_missing` | The owning route was removed from the config. Add it back for one run. |
| `legacy_ambiguous` | An older row, synced before this version, names a space that several stores share, and no single store holds the copy. Remove the stale copy by hand, or give the routes distinct `space` names for one run. |

### Refreshing documents federated by an earlier version

Copies federated before this version carry no exact project key. Search does not serve
them, and `aitopsy search` reports how many there are. Refresh them once:

```bash
aitopsy federate-specs --dry-run    # shows would_upsert for each older document
aitopsy federate-specs              # rewrites them in place, under the same source keys
```

The upgrade itself changes no data. It adds empty columns and does not migrate the board
from a read-only command.

## A complete local run

```bash
aitopsy plan-run --root ~/transcripts
aitopsy work claim --run "$PLAN_ID" --worker me --out pack.json   # answer, then:
aitopsy work submit "$LEASE_ID" answer.json
aitopsy run --plan "$PLAN_ID"
aitopsy verify --run "$PLAN_ID" --level all
aitopsy sync
aitopsy search "pool timeout" --workspace ~/projects/alpha
aitopsy search --browse --workspace ~/projects/alpha     # or browse it without a query
aitopsy show "$SPAN_REF"
```
