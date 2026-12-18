# Contributing to Aitopsy

Start with [the offline demo](README.md#try-it-without-your-chat-history). Use a
temporary profile and invented data for tests and issue reports. Include the
Python version, OS, source format and a minimal synthetic example when reporting
a parsing problem. See [SECURITY.md](SECURITY.md) for private reports.

For a manual experiment, give `plan-run` an explicit `--root` pointing to an
invented test profile and use temporary `--state-dir` and `--config` paths.
Changing the state directory controls where snapshots go. With no source root,
discovery can still read chat stores from your home and the Windows profile
under WSL. The offline examples and test fixtures use temporary profiles.

## Development

Python 3.11 or newer is required. The base CLI uses the standard library.
Optional integrations load dependencies only when requested. With uv available,
the following commands create a development environment and run the checks.

```bash
uv sync --locked --group dev
uv run ruff check src tests scripts
uv run pytest -q
python scripts/check_hygiene.py --public
```

The shared `tests/conftest.py` gives every test session disposable home,
application data and XDG directories, including the separate Windows profile
that discovery reads under WSL. A test that omits `--root` therefore cannot
reach a developer's real chat stores. Keep this isolation when you add test
packages, and still pass an explicit `--root` and a temporary `--state-dir`
in tests that plan a run.

Keep earlier SQL migrations unchanged and add the next numbered migration
when necessary. Cover schema upgrades, concurrent application and replay.
Keep source fixtures synthetic and run the golden tests after changes to
evidence, privacy, extraction or delivery. Test corrections and exclusions
alongside successful extraction. For a new adapter, see [the plugin contract](docs/plugin-abi.md).

Both examples and the benchmark run against the checkout with the standard
library only. Run them after changes to extraction, lessons or delivery.

```bash
PYTHONPATH=src python3 -S examples/lessons_demo.py
PYTHONPATH=src python3 -S examples/offline_demo.py
PYTHONPATH=src python3 -S scripts/usefulness_benchmark.py
```

A new command or option belongs in the parser, its `--help` text,
`schemas/v1/cli.json` and [the command reference](docs/cli-and-config.md).
Shell examples in the documentation must parse with the current CLI.

## Local release checks

Build in a clean source directory with a fresh output directory. Review the
source manifest, license, version, changelog, generated metadata and any
operator-specific denylist. The optional `AITOPSY_HYGIENE_DENYLIST` environment
variable accepts a file outside the checkout with one term per line.

```bash
uv build --out-dir dist
python scripts/check_release.py --dist dist
```

The checker compares runtime files between the sdist and wheel, inspects
packaged contents, and runs the demo against the wheel with third-party
packages disabled. It executes code from these artifacts. Only check trusted
local builds. CI runs on Linux, macOS and Windows. Record actual platform
results before tagging a release. None of these commands publishes packages.
