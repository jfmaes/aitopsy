"""Each value keeps the row, cell or label that names it (synthetic).

"Port 8080 for one host, port 9090 for another" supported the first host on the second
host's port: the cited value was bound to "port" alone, which both members share, and a
pipe never ended a value's words, so the faithful shortening was refused as an exchange
with its neighbour's number. "Used: 12 GB of 40 GB" supported "Used: 40 GB": the total
was never told apart from the amount its label states. A value now keeps the members of
its own row, cell or list item (a line, then a pipe or a semicolon, then a comma, where a
span still holds two values) and an amount the label before it ("Used:", "Booked:", "we
store") with the total after "of" or "out of" kept apart. Both directions are refused,
faithful shortenings, unit conversions, equal values and exact quotes kept, at the shared
check, Map, Fold, a Fold proposal and the real CLI journey. Synthetic data only.
"""

from __future__ import annotations

import time

import pytest
from test_support_verb_forms import _anchor, _deliver, _map, _proposed

from aitopsy.policy.support import Evidence, check_support, fold_text_support


def _whole(text: str) -> Evidence:
    return Evidence(text, context=text, offset=0, author="human_typed")


# (name, evidence, faithful forms, swapped forms)
ROWS = [
    ("comma list", "Port 7001 for alpha.example.net, port 7002 for beta.example.net in "
     "src/gate.py.",
     ["alpha.example.net uses port 7001 in src/gate.py.",
      "beta.example.net uses port 7002 in src/gate.py."],
     ["alpha.example.net uses port 7002 in src/gate.py.",
      "beta.example.net uses port 7001 in src/gate.py."]),
    ("pipe cells on one line", "Port 6110 for north.example.net | Port 6111 for "
     "south.example.net in src/gate.py.",
     ["north.example.net uses port 6110 in src/gate.py.",
      "south.example.net uses port 6111 in src/gate.py."],
     ["north.example.net uses port 6111 in src/gate.py.",
      "south.example.net uses port 6110 in src/gate.py."]),
    ("semicolons", "alpha.example.net: port 5301; beta.example.net: port 5302 in src/gate.py.",
     ["alpha.example.net uses port 5301 in src/gate.py.",
      "beta.example.net uses port 5302 in src/gate.py."],
     ["alpha.example.net uses port 5302 in src/gate.py.",
      "beta.example.net uses port 5301 in src/gate.py."]),
    ("table with header", "Host | Port\nnorth.example.net | 4401\nsouth.example.net | 4402 "
     "in src/gate.py.",
     ["north.example.net uses port 4401 in src/gate.py.",
      "south.example.net uses port 4402 in src/gate.py."],
     ["north.example.net uses port 4402 in src/gate.py.",
      "south.example.net uses port 4401 in src/gate.py."]),
    ("bordered rows, value first", "| Port | Host |\n| 3801 | east.example.net |\n"
     "| 3802 | west.example.net |\nin src/gate.py.",
     ["east.example.net uses port 3801 in src/gate.py.",
      "west.example.net uses port 3802 in src/gate.py."],
     ["east.example.net uses port 3802 in src/gate.py.",
      "west.example.net uses port 3801 in src/gate.py."]),
    ("blank lines between rows", "east.example.net | port 2201\n\n\nwest.example.net | "
     "port 2202 in src/gate.py.",
     ["east.example.net uses port 2201 in src/gate.py.",
      "west.example.net uses port 2202 in src/gate.py."],
     ["east.example.net uses port 2202 in src/gate.py.",
      "west.example.net uses port 2201 in src/gate.py."]),
    ("row label after the value", "Port 9301 | east.example.net\nPort 9302 | "
     "west.example.net in src/gate.py.",
     ["east.example.net uses port 9301 in src/gate.py.",
      "west.example.net uses port 9302 in src/gate.py."],
     ["east.example.net uses port 9302 in src/gate.py.",
      "west.example.net uses port 9301 in src/gate.py."]),
    ("labelled amount", "Used: 18 GB of 64 GB on the share in src/share.py.",
     ["Used: 18 GB on the share in src/share.py.",
      "Used: 18000 MB on the share in src/share.py."],
     ["Used: 64 GB on the share in src/share.py.",
      "Used: 64000 MB on the share in src/share.py."]),
    ("counted noun only at the end", "Booked: 6 of 30 rooms for the retreat in src/rooms.py.",
     ["Booked: 6 rooms for the retreat in src/rooms.py."],
     ["Booked: 30 rooms for the retreat in src/rooms.py."]),
    ("out of", "Spent: 3 hours out of 8 hours on review in src/hours.py.",
     ["Spent: 3 hours on review in src/hours.py."],
     ["Spent: 8 hours on review in src/hours.py."]),
    ("verb as the label", "We archive 5 GB of 25 GB on tape in src/tape.py.",
     ["We archive 5 GB on tape in src/tape.py."],
     ["We archive 25 GB on tape in src/tape.py."]),
    ("separate labels", "Total: 64 GB, used: 18 GB on the share in src/share.py.",
     ["Used: 18 GB on the share in src/share.py.",
      "Total: 64 GB on the share in src/share.py."],
     ["Used: 64 GB on the share in src/share.py.",
      "Total: 18 GB on the share in src/share.py."]),
]

FAITHFUL = [(f"{name} {i}", ev, claim) for name, ev, good, _ in ROWS
            for i, claim in enumerate(good)]
SWAPPED = [(f"{name} {i}", ev, claim) for name, ev, _, bad in ROWS
           for i, claim in enumerate(bad)]

# (name, evidence, restatement): equal values, exact quotes and forms the binding must keep
KEPT = [
    ("equal ports", "Port 7001 for alpha.example.net, port 7001 for beta.example.net in "
     "src/gate.py.", "beta.example.net uses port 7001 in src/gate.py."),
    ("equal amount and total", "Used: 40 GB of 40 GB on the share in src/share.py.",
     "Used: 40 GB on the share in src/share.py."),
    ("both members restated", "Port 7001 for alpha.example.net, port 7002 for "
     "beta.example.net in src/gate.py.",
     "alpha.example.net uses port 7001 and beta.example.net uses port 7002 in src/gate.py."),
    ("amount with its total", "Used: 18 GB of 64 GB on the share in src/share.py.",
     "Used: 18 GB of 64 GB on the share in src/share.py."),
    ("exact table", "Host | Port\nnorth.example.net | 4401\nsouth.example.net | 4402 in "
     "src/gate.py.", "Host | Port\nnorth.example.net | 4401\nsouth.example.net | 4402 in "
     "src/gate.py."),
    ("a count of a known set", "Restart 2 of the 5 workers in src/pool.py.",
     "Restart 2 of the 5 workers in src/pool.py."),
    ("a rate beside a host", "Poll alpha.example.net every 30 seconds in src/gate.py.",
     "Poll alpha.example.net every 30 seconds in src/gate.py."),
    ("a value naming the object", "Crate 7 holds 12 bottles in src/cellar.py.",
     "Crate 7 holds 12 bottles in src/cellar.py."),
]

# (name, evidence, wrong restatement): still refused, whatever the binding reads
STILL_REFUSED = [
    ("value absent", "Port 7001 for alpha.example.net, port 7002 for beta.example.net in "
     "src/gate.py.", "alpha.example.net uses port 7003 in src/gate.py."),
    ("swapped amount and total", "Used: 18 GB of 64 GB on the share in src/share.py.",
     "Used: 64 GB of 18 GB on the share in src/share.py."),
]


@pytest.mark.parametrize(("name", "evidence", "claim"), FAITHFUL, ids=[c[0] for c in FAITHFUL])
def test_a_value_restated_with_its_own_member_keeps_support(name, evidence, claim):
    assert check_support(evidence, [_whole(evidence)]), name
    verdict = check_support(claim, [_whole(evidence)])
    assert verdict, (name, verdict.describe())


@pytest.mark.parametrize(("name", "evidence", "claim"), SWAPPED, ids=[c[0] for c in SWAPPED])
def test_a_value_borrowed_from_another_member_is_refused(name, evidence, claim):
    verdict = check_support(claim, [_whole(evidence)])
    assert not verdict, (name, claim)
    assert verdict.reason in {"condition", "value_binding"}, (name, verdict.describe())


@pytest.mark.parametrize(("name", "evidence", "claim"), KEPT, ids=[c[0] for c in KEPT])
def test_equal_values_and_exact_quotes_keep_support(name, evidence, claim):
    verdict = check_support(claim, [_whole(evidence)])
    assert verdict, (name, verdict.describe())


@pytest.mark.parametrize(("name", "evidence", "claim"), STILL_REFUSED,
                         ids=[c[0] for c in STILL_REFUSED])
def test_other_wrong_values_stay_refused(name, evidence, claim):
    assert not check_support(claim, [_whole(evidence)]), name


# -- Map, Fold and a Fold proposal read the same binding ----------------------------------------
STAGES = [
    ("pipe cells", "Port 6110 for north.example.net | Port 6111 for south.example.net in "
     "src/gate.py.", "north.example.net uses port 6110 in src/gate.py.",
     "north.example.net uses port 6111 in src/gate.py."),
    ("labelled amount", "Booked: 6 of 30 rooms for the retreat in src/rooms.py.",
     "Booked: 6 rooms for the retreat in src/rooms.py.",
     "Booked: 30 rooms for the retreat in src/rooms.py."),
]


@pytest.mark.parametrize(("name", "evidence", "good", "bad"), STAGES, ids=[s[0] for s in STAGES])
def test_map_and_fold_keep_the_member_and_refuse_the_borrowed_value(name, evidence, good, bad):
    anchor = _anchor(evidence)
    rows = [{"claim": evidence, "quote": evidence}]
    kept, reasons = _map(evidence, good, anchor)
    assert kept is not None and kept.claim == good, (name, reasons)
    assert fold_text_support("ADD_DECISION", good, rows), name
    assert _proposed(evidence, evidence, anchor), name  # the exact quote, a stable control
    kept, reasons = _map(evidence, bad, anchor)
    assert kept is None and reasons, (name, reasons)
    assert not fold_text_support("ADD_DECISION", bad, rows), name
    assert not _proposed(bad, evidence, anchor), name


def test_binding_a_long_table_stays_bounded():
    rows = " | ".join(f"Port {5000 + i} for h{i}.example.net" for i in range(400))
    evidence = f"{rows} in src/gate.py."
    start = time.perf_counter()
    assert check_support("h7.example.net uses port 5007 in src/gate.py.", [_whole(evidence)])
    assert not check_support("h7.example.net uses port 5008 in src/gate.py.",
                             [_whole(evidence)])
    assert time.perf_counter() - start < 5.0


# -- the real CLI: pull worker -> Map -> run -> verify -> sync -------------------------------
JOURNEYS = [
    ("table row", "Host | Port\nnorth.example.net | 4401\nsouth.example.net | 4402 in "
     "src/gate.py.", "north.example.net uses port 4401 in src/gate.py.",
     "north.example.net uses port 4402 in src/gate.py."),
    ("capacity", "Used: 18 GB of 64 GB on the share in src/share.py.",
     "Used: 18 GB on the share in src/share.py.",
     "Used: 64 GB on the share in src/share.py."),
]


@pytest.mark.parametrize(("name", "typed", "good", "bad"), JOURNEYS, ids=[j[0] for j in JOURNEYS])
def test_the_cli_delivers_the_own_value_and_never_a_borrowed_one(tmp_path, name, typed, good,
                                                                 bad):
    accepted, bodies = _deliver(tmp_path / "good", typed, good)
    assert accepted and len(bodies) == 1 and good in bodies[0], (name, bodies)
    _accepted, bodies = _deliver(tmp_path / "bad", typed, bad)
    assert not any(bad in body for body in bodies), (name, bodies)
    assert not bodies, (name, bodies)
