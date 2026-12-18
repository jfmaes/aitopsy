# ADR 0002 — Keep deployment policy separate from portable evidence processing

## Decision

The portable package uses the existing plugin registry and an empty set of
site-specific settings. A downstream build may supply a package-local set of
immutable restrictions and lazy sink descriptors. The standard build excludes
that package and its tests from both archive formats. The release checker runs
from a clean directory, compares runtime files and tests the wheel in isolation.

We considered embedding hashed client names. Short names can be recovered
from hashes and can cause unexplained exclusions on unrelated installations.
Private settings and their history must stay outside the published snapshot.
No new service, database or inference dependency is needed.

## Evidence contract

Keep typed, pasted and generated material distinguishable from ingestion to
delivery. Working notes can help diagnose a run, but cannot independently
establish an identity fact. Source-specific exceptions tied to a person's name
or domain would miss the next invented relationship. Ground profile claims in
a single verified statement, keep them private, and direct durable public facts
to curated documents. Archive evidence and use explicit suppression for corrections.

## Consequences

The default screen favors precision over coverage for biography. Older
unverified items may be held at delivery. Existing remote copies need explicit
curation. Run the synthetic tests and the release checker for each edition.
