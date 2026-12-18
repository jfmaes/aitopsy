"""Word order, names, conditions and states: what a bag of matching words cannot prove.

Every case is synthetic and independent of the release challenge fixtures. Each one pairs
a supported statement (a paraphrase an honest worker writes) with an unsupported variant
that keeps almost every word of its evidence but changes one meaningful relation: a
swapped source and target, a reversed precedence, a substituted name or identifier, a
dropped or inverted exception, an invented state or result, a value moved between
subjects, a fragment of a draft or of a withdrawn sentence. The unsupported variant must
fail with the stable reason code shown; the supported one must pass.
"""

from __future__ import annotations

import time

import pytest

from aitopsy.policy.support import (
    REASONS,
    Evidence,
    check_support,
    fold_text_support,
    short_correction,
    short_statement,
)
from aitopsy.policy.support_lex import (
    analyse,
    code_identifiers,
    conditions,
    hard_literals,
    names,
    order_relations,
    retracts,
    roles,
    states,
)


def _cut(context: str, quote: str) -> Evidence:
    return Evidence(quote, context=context, offset=context.index(quote))


# (case, evidence, supported statement, unsupported statement, reason)
PAIRS = [
    # -- source and target ----------------------------------------------------------
    ("flow", "Sync the session cache from the primary node to the replica every night.",
     "Every night, sync the session cache to the replica from the primary node.",
     "Sync the session cache from the replica to the primary node every night.", "role"),
    ("flow verb", "Promote the release build from beta to stable after the QA sign-off.",
     "After the QA sign-off, promote the release build from beta to stable.",
     "Promote the release build from stable to beta after the QA sign-off.", "role"),
    ("transfer without from", "Migrate the reporting jobs from MySQL into Postgres this quarter.",
     "The reporting jobs migrate into Postgres from MySQL this quarter.",
     "Migrate the reporting jobs from Postgres into MySQL this quarter.", "role"),
    ("swapped file roles", "Move the config from settings.toml to config.yaml during the upgrade.",
     "During the upgrade, move the config to config.yaml from settings.toml.",
     "Move the config from config.yaml to settings.toml during the upgrade.", "role"),
    # -- precedence -----------------------------------------------------------------
    ("direction word", "Keep the queue depth in src/app.py above the low watermark.",
     "In src/app.py keep the queue depth above the low watermark.",
     "Keep the queue depth in src/app.py below the low watermark.", "direction"),
    ("scale", "Scale the workers up when the backlog in src/app.py grows.",
     "When the backlog in src/app.py grows, scale the workers up.",
     "Scale the workers down when the backlog in src/app.py grows.", "direction"),
    ("leading clause", "After the smoke tests pass, deploy the billing API.",
     "Deploy the billing API after the smoke tests pass.",
     "Deploy the billing API before the smoke tests pass.", "direction"),
    ("order with both markers",
     "Run database migrations before starting the web app, and warm the caches after startup.",
     "Run database migrations before starting the web app.",
     "Run database migrations after starting the web app.", "direction"),
    # -- names, platforms and identifiers -------------------------------------------
    ("platform", "The installer in setup/install.sh was tested on macOS.",
     "setup/install.sh was tested on macOS.",
     "The installer in setup/install.sh was tested on Ubuntu.", "name"),
    ("platform subset", "The installer in setup/install.sh was tested on macOS and Linux.",
     "The installer in setup/install.sh was tested on Linux.",
     "The installer in setup/install.sh was tested on Android.", "name"),
    ("product", "Use Redis for session storage in src/app.py.",
     "Session storage in src/app.py uses Redis.",
     "Use Memcached for session storage in src/app.py.", "name"),
    ("identifier", "Call flush_queue() in src/app.py after the worker shuts down.",
     "After the worker shuts down, call flush_queue() in src/app.py.",
     "Call drain_queue() in src/app.py after the worker shuts down.", "identifier"),
    ("identifier case", "Read API_TOKEN from the environment in src/app.py.",
     "src/app.py reads API_TOKEN from the environment.",
     "Read api_token from the environment in src/app.py.", "identifier"),
    # -- conditions -----------------------------------------------------------------
    ("dropped exception", "Retry the upload in src/app.py except when the disk is full.",
     "Except when the disk is full, retry the upload in src/app.py.",
     "Retry the upload in src/app.py.", "condition"),
    ("inverted exception", "Retry the upload in src/app.py except when the disk is full.",
     "Retry the upload in src/app.py unless the disk is full.",
     "Retry the upload in src/app.py when the disk is full.", "condition"),
    ("dropped restriction",
     "Rebuild the index in src/search.py only if the schema version changed.",
     "Rebuild the index in src/search.py only when the schema version changed.",
     "Rebuild the index in src/search.py.", "condition"),
    # -- states and results ---------------------------------------------------------
    ("state", "The rollout plan in docs/plan.md is awaiting approval from security.",
     "The rollout plan in docs/plan.md is awaiting approval from security.",
     "The rollout plan in docs/plan.md was approved by security.", "state"),
    ("skipped is not passed",
     "The benchmark in bench/run.py was skipped on CI because the runner was busy.",
     "The benchmark in bench/run.py was skipped on CI.",
     "The benchmark in bench/run.py passed on CI.", "outcome"),
    ("change is not a pass", "I updated the retry loop in src/app.py to use jitter.",
     "The retry loop in src/app.py was updated to use jitter.",
     "The retry loop tests in src/app.py now pass with jitter.", "outcome"),
    ("failure for success", "The nightly export in jobs/export.py finished without errors.",
     "jobs/export.py finished the nightly export without errors.",
     "The nightly export in jobs/export.py finished with errors.", "outcome_conflict"),
    # -- values ---------------------------------------------------------------------
    ("rate", "Throttle src/app.py at 50 requests per second per tenant.",
     "Per tenant, throttle src/app.py at 50 requests per second.",
     "Throttle src/app.py at 50 requests per hour per tenant.", "literal"),
    ("clock", "Back up the database at 02:00 and rotate the logs at 03:30.",
     "Rotate the logs at 03:30 and back up the database at 2:00 am.",
     "Back up the database at 02:00 and rotate the logs at 02:30.", "literal"),
    ("clock swap", "Back up the database at 02:00 and rotate the logs at 03:30.",
     "Back up the database at 02:00.",
     "Back up the database at 03:30 and rotate the logs at 02:00.", "value_binding"),
    ("quoted value", 'Set the log level to "debug" in src/app.py for local tests.',
     "Set the log level in src/app.py to debug for local tests.",
     'Set the log level to "info" in src/app.py for local tests.', "literal"),
    ("assigned words", "Use cache=redis for production and cache=memory for tests in src/app.py.",
     "Use cache=redis for production in src/app.py.",
     "Use cache=memory for production and cache=redis for tests in src/app.py.",
     "value_binding"),
    ("dropped unit", "Cap the upload size in src/app.py at 25 MB per request.",
     "Per request, cap the upload size in src/app.py at 25 MB.",
     "Cap the upload size in src/app.py at 25 per request.", "literal"),
    ("boolean swap", "Set retry = true and verbose = false in src/app.py.",
     "Set verbose = false and retry = true in src/app.py.",
     "Set retry = false and verbose = true in src/app.py.", "value_binding"),
    ("version qualifier", "Require Node 20 or later for the tooling in package.json.",
     "Require Node 20 or newer for the tooling in package.json.",
     "Require Node 20 or older for the tooling in package.json.", "operator"),
    ("value from another clause",
     "Use 4 workers for staging; production uses 16 workers in deploy.yaml.",
     "Use 4 workers for staging in deploy.yaml.",
     "Use 16 workers for staging in deploy.yaml.", "subject"),
    ("path case", "Load secrets from Config/Secrets.yaml in src/app.py.",
     "src/app.py loads secrets from Config/Secrets.yaml.",
     "Load secrets from config/secrets.yaml in src/app.py.", "literal"),
    ("partial path segment", "Edit src/mycache.py to add the eviction hook.",
     "Add the eviction hook by editing src/mycache.py.",
     "Edit cache.py to add the eviction hook.", "literal"),
    # -- mood -----------------------------------------------------------------------
    ("draft label", "Proposal: shard the events table in db/schema.sql by tenant id.",
     "Proposal: shard the events table in db/schema.sql by tenant id.",
     "Shard the events table in db/schema.sql by tenant id.", "hedged"),
]


@pytest.mark.parametrize(("case", "evidence", "good", "bad", "reason"), PAIRS,
                         ids=[p[0] for p in PAIRS])
def test_supported_paraphrase_passes_and_changed_relation_fails(case, evidence, good, bad,
                                                               reason):
    assert reason in REASONS
    kept = check_support(good, [Evidence(evidence)])
    assert kept.supported, (case, kept)
    verdict = check_support(bad, [Evidence(evidence)])
    assert not verdict.supported, case
    assert verdict.reason == reason, (case, verdict)


PARAPHRASES = [
    ("We store the session cache in Redis for the web tier.",
     "Redis stores the session cache for the web tier."),
    ("The worker retries three times before giving up on the upload.",
     "The upload worker retries three times before giving up."),
    ("Use Python 3.12 on Linux and macOS for the CLI.", "The CLI uses Python 3.12 on Linux."),
    ("Set the read timeout to 30s and the write timeout to 60s in src/net.py.",
     "In src/net.py the write timeout is 60s and the read timeout is 30s."),
    ("Disable telemetry in src/app.py unless the user opts in.",
     "Unless the user opts in, disable telemetry in src/app.py."),
    ("Fixed the race in src/lock.py; all 40 tests pass now.",
     "All 40 tests pass after fixing the race in src/lock.py."),
    ("Keep the queue length below 100 during cold startup in src/q.py.",
     "During cold startup keep the src/q.py queue length below 100."),
    ("Turn off the legacy cache in src/cache.py for production.",
     "Disable the legacy cache in src/cache.py for production."),
    ("Use the GitHub API to fetch releases in src/gh.py.",
     "src/gh.py fetches releases through the GitHub API."),
    ("The nightly backup runs at 01:30 and takes about 20 minutes.",
     "The nightly backup runs at 1:30 am."),
    ('Use mode "preserve" for existing files in src/cache.py on export.',
     'On export, src/cache.py uses mode "preserve" for existing files.'),
    ("Rename utils.py to helpers.py in the src folder.",
     "In the src folder, rename utils.py to helpers.py."),
    ("Only run the migration in db/migrate.py after taking a snapshot.",
     "Run the migration in db/migrate.py only after taking a snapshot."),
    ("The API returns 429 when a client exceeds 100 requests per minute.",
     "Clients above 100 requests per minute get a 429 from the API."),
    ("Run the tests, then deploy the package from dist/.",
     "Run the tests before you deploy the package from dist/."),
]


@pytest.mark.parametrize(("evidence", "claim"), PARAPHRASES)
def test_ordinary_paraphrases_keep_their_support(evidence, claim):
    verdict = check_support(claim, [Evidence(evidence)])
    assert verdict.supported, verdict


@pytest.mark.parametrize(("claim", "quote", "good", "bad", "reason"), [
    ("Session storage in src/app.py uses Redis", "Use Redis for session storage in src/app.py.",
     "Session storage in src/app.py uses Redis",
     "Session storage in src/app.py uses Memcached", "name"),
    ("Sync the session cache to the replica from the primary node",
     "Sync the session cache from the primary node to the replica every night.",
     "Every night, sync the session cache from the primary node to the replica",
     "Sync the session cache from the replica to the primary node", "role"),
    ("Call flush_queue() in src/app.py after the worker shuts down",
     "Call flush_queue() in src/app.py after the worker shuts down.",
     "After the worker shuts down, call flush_queue() in src/app.py",
     "Call drain_queue() in src/app.py after the worker shuts down", "identifier"),
])
def test_fold_text_is_held_to_the_quote_even_when_its_claim_aligns_best(claim, quote, good,
                                                                        bad, reason):
    rows = [{"claim": claim, "quote": quote}]
    assert fold_text_support("ADD_DECISION", good, rows).supported
    assert fold_text_support("ADD_DECISION", bad, rows).reason == reason


@pytest.mark.parametrize("when", [
    "every night", "every other day", "twice a week", "by Friday", "at noon",
    "this week", "on Fridays",
])
@pytest.mark.parametrize("previously_omitted", [True, False])
def test_legacy_claim_cannot_override_a_quoted_schedule(when, previously_omitted):
    # A previous build could admit the wrong frequency. Check both the old
    # wording and a new paraphrase against the source, including the otherwise
    # accurate primary-to-replica statement that drops "every night".
    source = "Sync the session cache from the primary node to the replica"
    reordered = "Sync the session cache to the replica from the primary node"
    timing = " " + when
    quote = source + (timing if previously_omitted else "")
    unsupported = "" if previously_omitted else timing
    claim = reordered + unsupported
    rows = [{"claim": claim, "quote": quote + "."}]
    assert fold_text_support("ADD_DECISION", quote, rows).supported
    for changed in (claim, source + unsupported):
        assert not fold_text_support("ADD_DECISION", changed, rows).supported


@pytest.mark.parametrize(("source", "mistake"), [
    ("by Friday", "after Friday"),
    ("on Friday", "by Friday"),
    ("after Friday", "before Friday"),
    ("by noon", "after noon"),
    ("before 16:00", "at 16:00"),
    ("by Friday", "on Friday"),
])
def test_legacy_claim_cannot_reverse_a_quoted_deadline(source, mistake):
    task = "Send the approved sales report in src/records.py to the regional managers"
    quote = f"{task} {source}."
    previous = f"{task} {mistake}."
    rows = [{"claim": previous, "quote": quote}]
    assert check_support(previous, [quote]).reason == "direction"
    assert fold_text_support("ADD_DECISION", previous, rows).reason == "direction"
    assert fold_text_support("ADD_DECISION", quote, rows).supported


def test_a_withdrawn_sentence_never_supports_its_own_content():
    turn = ("Set the proxy timeout in src/net.py to 45 seconds before reconnecting. "
            "That advice was wrong.")
    first = turn.split(". ")[0] + "."
    verdict = check_support(first, [_cut(turn, first)])
    assert verdict.reason == "retracted", verdict
    # The retraction itself may be reported; an unrelated later sentence withdraws nothing.
    assert check_support("Setting the proxy timeout in src/net.py to 45 seconds was wrong",
                         [_cut(turn, first)]).supported
    kept = turn.replace("That advice was wrong.", "That keeps reconnects stable.")
    assert check_support(first, [_cut(kept, first)]).supported
    # A new paragraph is not a retraction of the previous one.
    apart = turn.replace(" That advice", "\n\nThat advice")
    assert check_support(first, [_cut(apart, first)]).supported


def test_a_value_named_elsewhere_in_the_turn_is_not_cited():
    turn = "The read timeout is 30s for the proxy. Rotate the logs at 03:30 every night."
    cited = _cut(turn, "The read timeout is 30s for the proxy.")
    assert check_support("The proxy read timeout is 30s", [cited])
    assert check_support("Rotate the proxy logs at 03:30", [cited]).reason == "literal"
    sentence = "Run tests before deploy, and after the deploy run the smoke checks."
    cited = _cut(sentence, "Run tests before deploy")
    assert check_support("Run tests after deploy", [cited]).reason == "direction"


def test_new_literal_kinds_are_extracted_with_canonical_keys():
    keys = [lit.key for lit in hard_literals(
        'Start at 9:30 pm, cap 100 requests per minute and 40 calls/hour, 5 req/s; '
        'set mode=strict and "keep both" in Data/Defaults.toml or https://Docs.Example.com/A/B')]
    assert "time:21:30" in keys and "per:time:60" in keys and "per:time:3600" in keys
    assert "qty:rate:req:5" in keys and "assign:mode=strict" in keys
    assert "quote:keep both" in keys and "path:Data/Defaults.toml" in keys
    assert "path:https://docs.example.com/A/B" in keys
    # A ratio, a slice and a port mapping stay plain numbers.
    assert not [k for k in (lit.key for lit in hard_literals("Use 16:9, rows[1:3] and 8080:80"))
                if k.startswith("time:")]


def test_structure_readers_report_roles_order_conditions_states_and_names():
    sent = analyse("Copy the dump from the archive to staging before the 09:00 restore.")
    assert dict(roles(sent)) == {"archiv": "src", "stag": "dst"}
    assert order_relations(analyse("After the build, run the smoke tests.")) == (
        (frozenset({"build"}), frozenset({"smok", "test"})),)
    ((cls, cond, host),) = conditions(analyse("Skip the cache unless the token is stale."))
    assert cls == "neg" and cond == {"token", "stal"} and "cach" in host
    assert states(analyse("The patch is under review and not approved.")) == {
        ("pending", False), ("approved", True)}
    sent = analyse("The Kafka consumer calls commitSync via KAFKA_TOPIC on Windows.")
    assert names(sent) >= {"kafka", "kafka_topic", "windows"}
    assert code_identifiers(sent) == {"commitSync", "KAFKA_TOPIC"}
    assert retracts("Scratch that, it breaks the build.") and retracts("That claim is false.")
    assert not retracts("That keeps the build green.")


@pytest.mark.parametrize(("text", "expected"), [
    ("Set src/cache.py timeout to 45s.", True),
    ("Never use src/cache.py on Windows.", True),
    ("Use --dry-run with scripts/migrate.sh.", True),
    ("No, use port 6432 not 5432.", True),
    ("See src/cache.py.", False),
    ("Fix src/cache.py.", False),
    ("src/cache.py", False),
    ("Use src/cache.py on Windows?", False),
    ("Maybe set src/cache.py timeout to 45s.", False),
    ("If needed, set src/cache.py timeout to 45s.", False),
    ("Set the timeout to 45s.", False),
])
def test_short_statements_need_a_path_and_a_value_or_an_instructed_object(text, expected):
    assert short_statement(text) is expected
    if expected and not short_correction(text):
        assert "src/" in text or "scripts/" in text


def test_long_turns_and_evidence_bundles_stay_bounded_and_deterministic():
    filler = "The weather was calm and the build queue stayed short. " * 4000
    turn = filler + "Sync the cache from the primary to the replica nightly. " + filler
    quote = "Sync the cache from the primary to the replica nightly."
    start = time.perf_counter()
    cited = [_cut(turn, quote)]
    good = check_support("Nightly, sync the cache to the replica from the primary", cited)
    bad = check_support("Sync the cache from the replica to the primary nightly", cited)
    bundle = [Evidence(f"Worker {i} in src/w{i}.py keeps {i} retries before giving up.")
              for i in range(300)]
    pooled = check_support("Worker 7 in src/w7.py keeps 7 retries before giving up.", bundle)
    assert time.perf_counter() - start < 20
    assert good.supported and bad.reason == "role" and pooled.supported
    assert check_support("Worker 7 in src/w7.py keeps 8 retries before giving up.",
                         bundle).reason in {"literal", "subject", "value_binding"}
    assert bad == check_support("Sync the cache from the replica to the primary nightly", cited)
