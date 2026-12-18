# Reviewing a questionable claim

A claim can be wrong even when every citation resolves. Treat the source label
as information about who supplied the evidence. Check the relationship, time,
subject and polarity before relying on the statement.

Read the action with both participants. A citation that says a vendor manager
notifies an account officer cannot support a claim that the officer notifies
the manager. Check the deadline, frequency and any prerequisite separately.
“Within ten days” allows earlier action. “After ten days” rules it out. If
the wording of a note changes any of these details, go back to the full
sentence before acting on it.

## Trace a term locally

```bash
aitopsy audit-claims --term pineworks --term draft.example --json
aitopsy audit-claims --harness antigravity --term pineworks --json
aitopsy audit-claims --antigravity-root /path/to/brain --term pineworks --json
```

The first two commands use the latest run unless you supply `--run ID`.
The third accepts repeated `--antigravity-root` arguments. Each directory should
contain conversation folders with `.system_generated/logs/transcript*.jsonl`.
It checks current files without opening or updating the run database.
To avoid counting a later discussion of your own search, add
`--before 2026-01-01T00:00:00Z` with a timezone-aware cutoff. With a cutoff,
`undated` and `after_cutoff` count omitted records. Records at the cutoff
are excluded. `changed` counts transcript pairs that changed or became
unreadable. `empty` counts conversations with no eligible nonblank records.
The two modes cover different populations. A frozen run can include imported
trajectories and generated files absent from a current transcript preview.

- Results are in the same order as the supplied terms. Matching is literal and
  case-insensitive. Repeated mentions within one turn count once. Terms and
  transcript text stay out of the report. Command arguments may appear in shell
  history, so never supply secrets as search terms.
- In board mode, `pinned` counts conversations read from a verified historical
  revision. `candidates_by_evidence` describes accepted extractions.
  `active_artifacts_by_evidence` covers artifacts whose verified references
  fall within the mapped segments in scope. It excludes restricted projects,
  blocked conversations, individual suppressed ranges and any document whose
  complete evidence is unavailable in the selection. A per-harness filter can omit
  a mixed-harness artifact. `excluded_turns` counts omitted turns within
  inspected conversations. Use `replay --verify` to verify all span hashes.
- `first_in_chat` counts which role first used that term in each eligible
  conversation. `context` checks 150 characters on each side of the first hit
  in each record. It looks for a negation or warning, a question, a typed
  self-report or identity wording, in that order. A warning can refer to
  another sentence. The first occurrence may itself quote an older source.
- `thinking_only` means every cited turn was model reasoning. `mixed_typed`
  includes human and other material. `active_ids` lists a bounded sample of
  artifacts for local review. A retracted artifact remains in the audit history.
- A mention can be a question, a denial, a tool echo or an assistant's draft.
  No count is a measured hallucination rate. An empty result only applies to
  the scanned material. Canonical documents and independent sink memories
  are outside this chat audit.

## Why some facts are held

The mapper sees quoted text from individual visible turns. It cannot quote
internal thinking or splice a person's question into an assistant's answer.
Handoff messages and machine-generated instructions do not gain credibility
when they recur. A domain found only in generated prose cannot justify a new
address in a claim.

One shared support check compares every generated statement with the sentence
it quotes. Map, Fold, compile, memory maps, delivery review, re-envelope and
`I18` all use it. Values, units, signed numbers, versions, comparison
operators, flags, paths and quoted option values must come from the cited
text and keep their own subject. Negation, conditions such as "unless" or
"only if", limits such as "only" or "temporarily", quantifiers, "must" versus
"may", and reported outcomes must survive the restatement. A permission
written with "can", "may" or "optional" cannot turn into an instruction that
drops it. A question, plan, request, draft or withdrawn sentence cannot
establish a fact. A quote from a policy described as obsolete cannot
establish current permission, even if the quoted words omit the attribution.
An observation alone cannot establish a requirement. A supported paraphrase
is labeled `chat_extract`.
`human_verified` needs every sentence to plainly restate a typed excerpt.

For a typed instruction, Map looks up to four turns ahead within its unit for
the next typed message. A clear reversal there can disqualify the earlier
quote even when an assistant answered in between. The same check runs on
the pinned conversation before delivery. A correction can omit the original
filename or amount. For example, “On second thought, set it to 30 seconds”
can withdraw the preceding instruction to set a timeout to 45 seconds.
A different file or a denial about a different action can leave the first
instruction intact. The original turn remains part of the history, subject
to the usual access checks.

This check can miss indirect wording, later reversals or a correction in a
newer version of the conversation. It can also hold an unrelated instruction
if the correction is ambiguous. Check the surrounding messages before acting.

“The clerk sends the report” records an action. It does not show that the
clerk had permission or an obligation to send it. Likewise, “The clerk was
forbidden to send the report” supplies no evidence that the clerk sent it.

“We asked the vendor to resend the report on Monday” records a request.
It gives no confirmation that the vendor sent anything. Keep the date
with the request. A later message confirming that the vendor sent it
can support a separate statement about the delivery.

Keep the plan and the outcome available together. If the auditor
planned to sign six forms and later signed four, look up both messages.
The first tells you how many were planned. The second tells you how
many were signed. If the auditor instead revised the plan from six
forms to four, the newer plan replaces the earlier one.

Check which item the action affected. “The customer asked to return
the second order but returned the first” confirms a return of the
first order. The request alone cannot establish that the second
order came back.

Keep each instruction with its own object. “Renew the parking permit and
cancel the gym membership” supports “Renew the parking permit”. The word
“renew” and the words “gym membership” both appear in the quotation, but
the instruction about the membership is to cancel it. Check the pairing
even when the two instructions share a subject or file location.

Check quantities against the item and recipient in the original message.
“Send four boxes to Eva and six bags to Leo” supports “Send six bags to
Leo”. A summary that sends four bags to Leo uses words and a number from
the message, but changes the quantity.

The word “respectively” pairs the first entries of two lists, then the
second entries, and so on. In “Give Ana and Ravi the agenda and the
minutes, respectively”, Ana gets the agenda and Ravi gets the minutes.
Check the positions in the same way when the author writes “in that order”.
Aitopsy can miss a change if the lists are complex or the note rephrases
them. Keep the full quotation and check with the author if the pairing
is unclear.

Read each field with its value, even in a table. In `Limit: 40 GB | Used: 25 GB`,
the amount in use is 25 GB. A note that says `Used: 40 GB` assigns the
limit to the wrong field. The same issue can arise with roles in parentheses.
In “Ana (billing) and Ravi (search)”, the billing contact is Ana.

When a row gives two amounts, check what each one measures. “Used 12 GB
of 40 GB” reports 12 GB in use. The larger number describes capacity.
When the same column contains several values, read across the row to
find the right person, host or item.

Check both sides of a choice. “We picked the train over the bus” still
names the bus, but the decision was to take the train. If a team
considered moving a file and then declined, an instruction to move
the file would reverse its decision.

When a decision changed, check which option the team actually adopted.
“We replaced the queue with a table” supports using the table. “We tried
to replace the queue with a table” leaves the result open. Read the
reply to a request too. A refusal at the end of the sentence can change
what the first clause means.

Check each action and its count separately. A job that ran three times
and failed twice had two failures. A correct second clause can also
make a mistaken first clause look plausible. Verify both against the
quoted words, especially when a note names a person or assigns a role.

Check which option the writer chose. If the team compared annual and
monthly plans, the comparison alone supports neither choice. Look for
the decision in the next sentence. A discussion of an upgrade does
not authorize it, even when the discussion names the exact server.

When an action repeats, check its date and count together. A service
that restarted once in March and six times in May did not restart
six times in March.

Check the reason separately. “Keep three copies” gives a count.
It says nothing about a contract requiring those copies. Likewise,
a message that says someone lives in a city gives no evidence that
they were born there. Open the source before acting on a summary.
The verification mark tells you whether the citation resolves to the
recorded words. A paraphrase can still misinterpret them.

Check the action even if the rest of the sentence is word for word.
“The exporter is retaining invoices” supports “The exporter keeps
invoices”. Changing “is retaining” to “purges” reverses the action.
When the English verb check rejects a change of wording, keep the
original phrase and reopen the quotation to confirm its meaning.
Keep the time of a change too. “The exporter no longer uploads invoices”
leaves room for earlier uploads. “The exporter never uploads invoices”
makes a broader claim.

When a rewrite moves an object, read the sentence in both directions.
“The clerk sends the auditor the report” can become “The report is sent
to the auditor by the clerk”. If the clerk becomes the recipient, the
claim has changed. A short statement needs the same care. “Workers are
validating records” gives no support for “Workers purge records”.

For example, “After talking to the auditor, the clerk prepared the
report for the controller” names two people besides the clerk. Only
the controller is the intended recipient. When reading a summary, look
for the words that connect the person to that particular action.
“Every auditor” names recipients. “Every week” gives a schedule.

A purpose can move without changing the instruction. “For validation,
split the file into groups” and “Split the file into groups for
validation” ask for the same action. Changing “split” to “merge”
reverses it. When a sentence starts with a time, place or condition,
check the verb that follows it against the original quotation.
The same applies when a summary leaves out a purpose or puts it
between the subject and verb. “The scheduler, for the auditor,
retains logs” still requires keeping the logs. If a location limits
the instruction, keep it too. “In staging” can make all the difference.

Shortening a sentence can change who did the work. “The clerk sent the
report to the auditor” supports “The clerk sent the report”. It gives
no reason to call the auditor the sender. In “The clerk notified the
auditor who deleted the logs”, the auditor deleted the logs. Verify
each action separately, especially when a summary leaves out a name.

“The exporter does not upload invoices” describes its current behavior.
Adding “anymore” implies that it used to upload them. “The exporter
no longer uploads invoices” makes that same historical claim. Check
that the quotation supports it for this action.

With a plural subject the verb can look like a noun. In “The account
officers email the warehouse managers about the checklist”, the officers
send the message. A shorter summary may omit the managers. Naming the
managers as senders changes the meaning.

Check the topic too. Suppose the officers email the managers about
invoices, and the managers email suppliers about schedules. The second
message establishes who sent the schedules. It gives no support for
“The managers email about invoices”. If the roles are ambiguous, keep
the original wording and open its citation.

Punctuation can matter. In “On Friday, the clerk, who briefed the
auditor, sent the report”, the clerk sent it. Putting the aside in
parentheses or between dashes leaves the sender unchanged. In “The
clerk briefed the auditor in the office on Monday who sent the report”,
the relative clause can describe the auditor. The check compares the
main action and its participants after removing up to two such phrases.
These English checks can miss a change or decline a faithful rewrite.

In “The clerk archived the safety report the auditor approved”, two
people acted on the same report. The auditor approved it and the
clerk archived it. This distinction also matters when one action
carries a requirement. “The clerk, who must sign the draft, archived
the report” says that the draft needs a signature. It gives no rule
about archiving reports.

In “The reports we checked on Tuesday expired on Friday”, the checks
happened on Tuesday and the reports expired on Friday. A shorter note
can say “The reports expired on Friday”. It should never assign the
expiration to the people who checked them.

The same applies when people share a title. In “The billing service
requested a token from the authentication service”, the billing service
made the request. In “The clerk archived the report that the auditor
approved on Monday”, the auditor approved it. Check the original if
the summary drops the name, date or location that distinguishes two
people or services.

Read each action with its subject, even when the passage contains
several sentences. “The auditor asked for an update. The clerk sent
the report to the controller.” supports delivery to the controller.
It says nothing about whether the auditor got a copy. Similarly,
“Weekly sales test results are retained” says what happens to the
results. The word “test” is part of their name.

For a setting, keep its condition attached. If the owner types
“Configure max_workers to 4 when batching is active” and later writes
“Set max_workers to 8 when batching is active”, the current record can
show 8. Open the later citation to see the condition. A worker cannot
make that change on the strength of the first message.

Check the state of each setting too. “Use the backup only when retries
are enabled and alerts are disabled” sets two conditions. Moving them
to the front preserves the instruction. Exchanging “enabled” and
“disabled” reverses it. The check can report `state` for this change.
Open the quotation if the names are similar or a pronoun could refer
to more than one setting.

In “With retries disabled, keep weekly reports”, the instruction is
to keep the reports. “Disabled” describes retries. When two settings
share a location, check the full names. “Email alerts in staging” and
“text alerts in staging” can have different states.

Keep all the prerequisites for one action. “With tracing and mirroring
disabled, archive the snapshots” requires both settings. A note that
mentions only tracing loses a condition. Separate observations such as
“Tracing and mirroring are disabled” can still be cited individually.
Adding a comma after a condition cannot change “archive” to “delete”.
If the condition says “When the queue is empty and the server is ready”,
keep both requirements. In “With alerts in `src/mail.py` disabled, the
exporter archives snapshots”, the path identifies the alerts. The
exporter still archives snapshots.

Read a longer list all the way to its last condition. “If the server
is ready, the queue is empty and tracing is enabled, start the import”
requires all three. Check the original when the punctuation leaves it
unclear where the list ends.

“If the tests pass, the migrations finish and the replicas catch up,
promote the standby” also sets three requirements. Keep all three even
when the writer leaves out the comma before “promote”. Quoting that
instruction provides no evidence that the tests have already passed.

“When migrations finish, tests pass and the lead signs the tag,
promote the build” requires a signature on that tag. A summary can
list the signature first. It must keep all three requirements, the
person responsible for the signature and the instruction to promote.
Changing “when” to “unless” reverses the instruction.
A qualifier can identify the required action. “The auditor sends
receipts to the clerk” includes who must receive them.

“The clerk did not send the report” records what happened. It cannot
establish that sending it was forbidden or impossible. A ban on sharing
a report also says nothing about whether the clerk can delete it.

Keep the whole rule when a quantity matters. “The limit must not be
zero when caching is active” is supported as written. Dropping “not”,
changing the value or clipping the condition changes the rule.
Written counts also matter in a report. A summary of “The clerk filed
twice and the office kept the receipts” can omit the second fact.
It cannot say the clerk filed once.

Keep the speaker and the date with the action they describe, even if
the writer leaves out “that”. In “Send the form we checked on Monday”,
the check happened on Monday. The sentence sets no deadline for sending
the form. “Tell the clerk we approved the form” credits the approval
to the speaker’s group.

If the same person did the same thing twice, check which place or
object goes with each date. “The driver visited the warehouse on
Monday and visited the factory on Thursday” supports a Thursday
factory visit. The word “visited” alone cannot establish the date.

Check each negative against its own action. “We do not upload invoices
and we do not send drafts” rules out both actions. In “We did not
build or test, and the deployment did not start”, the first negative
still covers both building and testing. A statement that
someone stopped doing something also says they used to do it.
“We do not send drafts” alone cannot establish that history.
In “The clerk who never sent a draft archived the report”, only
sending is negated. A new subject can also start a separate action.
“We did not upload the invoices and then the clerk sent the report”
confirms that the clerk sent it.

A number can be part of a name. In “Set count for shard 3 when idle is 4”,
the reading is 4 and the shard is 3. “Use count for shard 3 when idle is 10”
gives another measurement. To express a correction clearly, keep the same
measurement name and condition. For an instruction, write the assignment
explicitly, as in “Set delay for shard 3 to 10 when batching is active”.
The same distinction applies to a range. In “Set count for 10 to 20
workers when idle is 4”, the range identifies the group of workers.
Changing “Set count” to “Use count” can name a different metric.
This also applies to ranges such as “10 ms to 20 ms” and to a label
followed by a location, such as “tier 2 in production”. A shorthand
instruction can look like a measurement. Include “to” or “=” to make
an assignment clear, especially when it has a numeric condition.

For two different actions, look for an explicit correction. “Retain the
logs” and “Purge the logs” can both remain visible. If the second
instruction replaces the first, say which action it replaces. For
example, “Purge the logs instead of retaining the logs” makes the
change explicit. A `REINFORCES` label in Store-Diff records similarity.
Open both citations before treating that label as agreement.

For an older note, check the quotation again before using it. Search and
reports can withhold an unsupported rewrite on an older board. Opening
that board does not remove a copy already sent to a destination.

Read a memory map as an overview. For example, a test of backups can
pass while a restore test fails. The compiler checks the combination of
episode summaries and optional decisions. When a decision would make the
combined wording unsupported, it can leave that decision out of the map.
You can still search for a separate, eligible note and open its citation.
The compile counts `map_decisions_withheld` and `map_episodes_withheld`
appear when the check removes bullets from an overview.

A statement in brackets is still a claim. A worker cannot prefix an
accurate quotation with `[All tests passed]` unless the source supports
those words. Keep any genuine bracketed wording with its quotation.
When the source literally contains a label like `[human_verified]`, a
note displays it as `(human_verified]` to distinguish it from a label
assigned by the reader. Open the citation to see the original spelling.
The author's role and the wording of the original determine the tier.

The compiler adds its own category to a memory map. If it cannot
recognize the task class, it labels the episode `work` and checks the
episode text as usual. The bucket name on the count line must agree
with the saved category, including spaces and punctuation.

For common English dates and times, a change to the timing can produce a
`direction` refusal. “Send the form by Friday” allows an earlier submission.
“Send the form on Friday” specifies the day, and “send it after Friday”
requires waiting. The check recognizes a limited set of expressions. If the
deadline is implicit, open the original sentence to confirm it.

Adding or dropping the entire time limit can produce a `condition`
refusal. Check which action the date belongs to. A deadline for checking a
form cannot supply a deadline for sending it. A writer can still leave out
a separate fact and its date.
For example, “Send the form that the auditor reviewed on Monday”
dates the review. It gives no date for sending the form.
The same applies when a deadline appears inside a description of
the sender. In “The clerk who checked the draft by Friday sent
the report”, Friday was the deadline for checking the draft.

When a report gives two dates, check what happened on each one.
“The draft the editor approved on Thursday went live on Friday”
supports “The draft went live on Friday”. The same distinction applies
to clock times. In “The job scheduled at 09:00 failed at 11:00” the
failure happened at 11:00. A short note may focus on the failure.
When Fold rewrites a note that already includes both clock times,
it must preserve both values.

In “File signed invoices by Friday”, the word “signed” describes the
invoices. The deadline still applies. The same principle keeps “at night”
in “The clerk sends signed invoices at night”. A report of past work
can omit an incidental date. Keep the order of events, time windows and
recurrence. For example, “The export failed after midnight” records
the order, and “We sent the report every month” records a recurring
activity. Check the original when the timing affects a decision.

When a later message actually adds a time to an instruction, Fold keeps
the new version. For example, “Send the form” can become “Send the form
on Friday”. Moving “on Friday” to the front leaves the instruction
unchanged. Friday and Tuesday can describe separate occasions, so both
can stay visible. The same distinction applies to phrases such as “this
week” and “next week”. Check the dates in the cited messages before
acting on a relative date.

Check how often the action repeats. “Send the form on Fridays” sets a
schedule. “Send the form on Friday” names one day. A worker cannot drop
the schedule or add one to an instruction that gives none. A later
instruction from the user can change it. “Send the weekly report” names
the report and leaves the sending schedule open. Common English forms
such as “every month” and “monthly” can describe the same schedule.
When an older claim and its quotation disagree on timing, a new Fold
proposal must follow the quotation. This check leaves recorded history
unchanged.

For closely worded sentences, the check compares the action and the people
or systems on each side of it. For example, "the importer notifies the
exporter" cannot support "the exporter notifies the importer". It allows
some English synonyms such as "saves" and "stores". It also checks for new
restrictions on a noun and for a missing named place or platform. If a
rule applies in staging or on weekdays, a restatement must keep that
limit. A past event may still be described without the day it happened.
A mention of copying a file alone cannot justify saying it was uploaded.

Check short names against the words they replace. “Quality assurance”
can become “QA”. Keep the full wording when an abbreviation is ambiguous.
If cache entries expire after 60 seconds, a summary may call that duration
the cache TTL. The same number alone says nothing about CPU use.

For an unfamiliar name, keep its definition in the quoted text.
For example, “release freeze window (RFW)” defines the short form
locally. Matching letters can be misleading. A note that expands
“MFA” into “manual file access” can change the instruction completely.
Check the full name when two groups use the same initials.
An otherwise unchanged instruction can shorten a name such as
“Architecture Review Board” to “ARB”. When the source defines a term
in place, the note can use either the full name or its short form.
An abbreviation in a title, filename or literal string keeps its
spelling. For instance, a request to enter “API” as the display name
does not ask for “application programming interface”.
Keep the spelling of an unquoted label too. If the menu must display
SSO, replacing it with single sign-on changes what people will see.
This applies whether the instruction says “Set the tab name to SSO” or
“Use SSO as the tab name”. Check which words the user will actually see.

Keep a zero count when shortening a result. “Approved zero requests”
and “approved requests” say different things. Keep the count on a
rule too. “Do not sign the return twice” still allows one signature.
A separate observation, such as a second meeting on the same day,
can be omitted when it has no bearing on the claim.

Keep the number of repetitions with the action it counts. “Print two
labels twice” gives both the number of labels and the number of print
runs. “Retry the upload for account 2 twice” still requires two tries.
If the source limits downloads to “50 MB per user”, keep “per user”
with that amount. Dropping it can make a personal allowance sound like
a limit for the whole site. Check the time period as well. A limit of
“five exports per workspace per week” applies to each workspace for a week.
Dropping either part changes the limit.

An excerpt can begin at a heading. In “Advice per QA — check the
results in src/jobs.py”, the excerpt “QA — check the results in
src/jobs.py” keeps the original label. It remains a partial quotation.
Keep the whole sentence for measurements such as “The cost per CPU is
ten dollars”. Starting at “CPU” would change the meaning.
This also applies to a rate without a number, such as “requests per IP”.
If a date might be a deadline, include it in the quotation. A calendar
date introducing an attribution can be read as the date of the advice.

Check each rule on its own. Suppose one sentence says to approve an
order after payment and another says to cancel it after a failed
inspection. A summary saying to cancel the order after payment uses
words from both sentences and gives the wrong instruction.
One sentence can also contain two rules. “Run the linter before committing
and run the tests before merging” gives each check its own deadline.
A note about the tests alone must keep “before merging”.

An instruction can also have several prerequisites. If it says to
publish only after testing the build, checking the result and obtaining
approval, keep all three requirements. For lists whose order matters,
include the original order and any time words. Use the complete
sentence if the shorter version could change who must sign off.
For a requirement such as “Attach the receipt and the signed form”,
check that the note still calls for both documents.

The check matches words and patterns in English, with qualifier and negation
words also read in French, Spanish, Portuguese, German and Italian. It can
reject an honest paraphrase that uses a synonym and miss a change that is
reworded more freely. It cannot establish semantic entailment or the truth of
a statement. Recognizing environments and regions depends on the words
used. An unfamiliar abbreviation or a term embedded in a longer name
can escape the check. Open the source before applying a rule in a new
environment.

A quote from an assistant or tool turn is also held as `grounding.contested`
when the user's very next typed reply disputes it, such as "no, that is
wrong". This applies when both turns are in the run's frozen evidence. Older
runs without frozen context around the citation cannot be checked this way.

A worker can quote one whole visible sentence of 21 to 40 words and at most 420
characters when a shorter excerpt would drop the qualification its claim
depends on. The claim must repeat that sentence exactly. This is no general
license to quote at length. Questions, drafts, list items, commands, code,
tool output and personal details never qualify.

## Personal details and founding roles

Names, residence, age, birth dates, family and personal contact details count
as identity claims, together with personal sites, founding roles, business
ownership and affiliations. Patterns cover English, French, Portuguese,
Spanish, Italian and German. Only the user's own complete, unhedged,
first-person typed statement can support one, and it stays on the private
lane. A whole turn that contains such a detail is withheld from every worker
or reader that is not explicitly private. An assistant's or an imported
statement about the user never controls a workflow or a profile.

A direct, unambiguous self-report can pass when the whole typed turn, quote and
claim agree, including negations. This exception allows a short statement of
3–40 words and at most 300 characters. Fold keeps a history of founding-role
statements.

- A clear typed denial retires every affirmation it covers. This holds in both
  import orders.
- An affirmation that a current denial covers stays in history. A newer one is
  held with the fold reason `contested_role` for human review.
- Uncertain relations, such as a dated denial against an undated claim, also
  become `contested_role`. Nothing is retired and nothing is promoted.
- A statement in an untyped or unknown-provenance chat never retires or merges
  into a typed role.

`review-loss` counts these as `fold_history_contested_role`. A genuine reversal
by the user needs a review and, if appropriate, a fresh typed statement. The
screen does not prove truth, resolve all pronouns, infer legal ownership or
recognize every personal detail. It can also hold a figurative phrase. For a
stable public fact use a reviewed document in the federation manifest.

A typed preference in French, Spanish, Portuguese, German or Italian becomes a
rule only when the whole typed turn is that one plain sentence, repeated byte
for byte in the claim. An imported or assistant-written preference never
controls the user's workflow.

## Correct an older result

1. Inspect the citation locally with `aitopsy show '<span_ref>'`. This command
   displays the underlying text. Keep its output private. If the source changed
   since the run, add `--run RUN_ID --project KEY` to open the frozen version.
2. Review the artifact and its related memory maps before making changes.
   `aitopsy suppress --ids ARTIFACT_ID --reason BIO_CORRECTION --dry-run --json`
   previews the affected records. A term match alone is insufficient grounds for removal.
3. Back up the local state and check the destination's deletion policy. A remote
   sink may permanently retire a purged source key. After deciding to retract,
   remove `--dry-run` and use `aitopsy sync --retry` to deliver the retractions.
4. Check `aitopsy verify --level all`, `aitopsy replay --verify`, and a query
   against each affected destination. A previously delivered document remains
   searchable until that destination processes the retraction.

## Interpret the preview

`aitopsy re-envelope --dry-run --json` previews a provenance refresh. Review
`stats.held_grounding` and `hold_reasons`. Each document contributes its
first reason, so these counts do not measure error rates.

| Reason | What to check |
| --- | --- |
| `grounding.thinking` | At least one citation uses internal reasoning. Look for an independent visible source. |
| `grounding.multi_turn` or `grounding.source` | The excerpt spans roles, includes metadata, or comes from an ineligible source. |
| `grounding.profile` or `grounding.profile_render` | Check authorship, the complete original statement, negation, lane, title and body. |
| `grounding.uncited_host` | A domain-like token is missing from the supporting text. Dotted identifiers can trigger this check. |
| `grounding.unresolved`, `grounding.missing_projection` or `grounding.lane` | Review evidence history, project and effective privacy settings. |
| `grounding.unsupported` | The statement, rationale or memory-map bullet says more than its evidence. The reason code (`literal`, `polarity`, `condition`, `modality`, `subject`, ...) names the first mismatch. |
| `grounding.tier` | The stored label overstates the evidence, for example `human_verified` on a paraphrase. Re-envelope restamps a supported note as `chat_extract`. |
| `grounding.contested` | The user's next typed reply disputes the cited turn. Look for a later, undisputed statement. |
| `grounding.suppressed` | A withdrawal applies to the note, part of its citation or a repeated message. Check the withdrawal record before retrying. |

New runs enforce the current citation policy. Historical verification checks
the receipts that were originally recorded. A successful replay proves the
recorded bytes and ledger are consistent. It does not certify publication
under a later policy.

A withdrawal can block a note whose original words still pass verification.
For example, withdrawing an organization name can prevent delivery of a
longer statement that mentions it. The claim check still verifies the
original words, title, source and privacy lane. A new overview also checks
the exact passage behind each bullet. An independent sentence beside a
withdrawn excerpt can still supply its own citation.

Unsupported records stay on hold for review. They cannot gain a new label just because their live transcript
changed. A hold does not erase an earlier remote copy. Upgrading the code alone
does not remap completed runs or change deployed services.
