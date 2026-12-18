"""A newly authorized private reader can revisit omitted turns exactly once."""

from __future__ import annotations

import json
from pathlib import Path

import fixture_recipes as fr
import golden_driver as gd
import pytest

from aitopsy.commands._common import update_config

FACT = "Keep the color definitions in src/palette.py next to the daily report."
OTHER = "Render the invoice totals in src/ledger.py after formatting every line item."
DENIAL = "I never co-founded Northfield."
RECIPES = (
    gd.Recipe("color definitions", "knowledge_doc", FACT, "src/palette.py"),
    gd.Recipe("invoice totals", "knowledge_doc", OTHER, "src/ledger.py"),
    gd.Recipe("Northfield", "preference", DENIAL, "Northfield"),
)


@pytest.mark.parametrize("configured_backend", [False, True])
def test_private_reader_revisits_only_previously_withheld_chats(
    tmp_path: Path, configured_backend: bool,
) -> None:
    home = tmp_path / "home"
    fr.claude_session(home, "sess-1111aaaa", [("user", FACT), ("user", DENIAL)])
    fr.claude_session(home, "sess-2222bbbb", [("user", OTHER)])
    cli = gd.pull_cli(tmp_path)
    if configured_backend:
        # A separate configured endpoint cannot grant a pull worker private access.
        update_config(cli.config, {"privacy": {"private_backend": "http://127.0.0.1:9"}})
    _, original = gd.mode_a(cli, home, recipes=RECIPES)
    assert original["status"] == "COMPLETED"
    assert cli("run", "--incremental")["proven_unchanged"] == 2
    assert cli("run", "--incremental")["status"] == "NO_CHANGES"

    update_config(cli.config, {"inference": {"worker_lane": "private"}})
    upgraded = cli("run", "--incremental")
    assert upgraded["status"] == "AWAITING_WORKERS"
    assert upgraded["frozen_chats"] == upgraded["proven_unchanged"] == 1
    lease = cli("work", "claim", "--worker", "local-review")["lease"]
    prompt = json.dumps(lease["messages"])
    assert DENIAL in prompt and OTHER not in prompt
    data = gd.submission_for(lease, recipes=RECIPES)
    path = cli.write_json("review.json", data)
    assert cli("work", "submit", lease["lease_id"], path)["accepted"]
    assert cli("run", "--incremental")["status"] == "COMPLETED"
    assert cli("run", "--incremental")["status"] == "NO_CHANGES"
    for run in (original, upgraded):
        assert cli("verify", "--level", "all", "--run", run["run_id"])["ok"]
        assert cli("replay", "--verify", "--run", run["run_id"])["ok"]
