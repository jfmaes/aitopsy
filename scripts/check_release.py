#!/usr/bin/env python3
"""Check a freshly built wheel/sdist pair and run its offline demo without installing."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from email.parser import BytesParser
from pathlib import Path

import check_hygiene

SMOKE = """
import json, runpy, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import aitopsy
from aitopsy.board.migrate import load_migrations
from aitopsy.deployment import SINKS, RESTRICTIONS, CLAIM_HOLDS
from aitopsy.pipeline.verify import CHECKS, LEVELS
from aitopsy.sinks.registry import BUILTIN_SINKS
if Path(sys.argv[1]) not in Path(aitopsy.__file__).parents:
    raise RuntimeError("loaded another copy of aitopsy")
if aitopsy.__version__ != sys.argv[2]:
    raise RuntimeError("version mismatch")
if any(bool(value) != (sys.argv[3] == 'local') for value in (SINKS, RESTRICTIONS, CLAIM_HOLDS)):
    raise RuntimeError("unexpected deployment settings")
if not load_migrations():
    raise RuntimeError("missing packaged SQL")
required = {f"I{i}" for i in range(1, 19)}
if not required.issubset(CHECKS) or set(LEVELS["all"]) != set(CHECKS):
    raise RuntimeError("incomplete verification checks in package")
for name, module, factory, _ in SINKS:
    import importlib
    if name not in BUILTIN_SINKS or not hasattr(importlib.import_module(module), factory):
        raise RuntimeError("incomplete deployment")
runpy.run_path(sys.argv[4], run_name="__main__")
"""


def require(ok: bool, message: str) -> None:
    if not ok:
        raise SystemExit(message)


def verify_pair(dist: Path, *, local: bool = False) -> dict:
    wheels = list(dist.glob("*.whl"))
    sdists = list(dist.glob("*.tar.gz"))
    require(len(wheels) == len(sdists) == 1, "expected exactly one wheel and one sdist")
    wheel, sdist = wheels[0], sdists[0]
    issues, scanned = check_hygiene.check_dist(
        dist, check_hygiene.load_denylist(None), public=not local
    )
    if issues:
        for issue in issues[:20]:
            print(f"{issue.location}:{issue.line}: {issue.rule}", file=sys.stderr)
        raise SystemExit(f"release hygiene failed with {len(issues)} violations")
    with zipfile.ZipFile(wheel) as wz, tarfile.open(sdist) as tz:
        members = set(wz.namelist())
        require(len(members) == len(wz.infolist()), "duplicate wheel members")
        (metadata,) = [name for name in members if name.endswith(".dist-info/METADATA")]
        message = BytesParser().parsebytes(wz.read(metadata))
        version = str(message["Version"])
        require(message["Name"] == "aitopsy", "wrong project name")
        require(("+" in version) == local, "unexpected version for this edition")
        prefix = f"aitopsy-{version}/"
        sources = {f.name for f in tz if f.isfile()}
        require(len(sources) == sum(f.isfile() for f in tz), "duplicate sdist members")
        require(all(name.startswith(prefix) for name in sources), "sdist version mismatch")
        for path in (
            "README.md",
            "LICENSE",
            "scripts/check_hygiene.py",
            "examples/offline_demo.py",
        ):
            require(prefix + path in sources, f"source distribution is missing {path}")
        for path in ("aitopsy/cli.py", "aitopsy/schemas/v1/cli.json"):
            require(path in members, f"wheel is missing {path}")
        require(
            any(f.endswith(".dist-info/licenses/LICENSE") for f in members), "wheel has no license"
        )
        entry = metadata.removesuffix("METADATA") + "entry_points.txt"
        require(
            b"aitopsy=aitopsy.cli:main" in wz.read(entry).replace(b" ", b""),
            "missing console script",
        )
        # Verify byte parity, including migrations and machine-readable contracts.
        runtime = {name for name in members if name.startswith("aitopsy/")}
        expected = set()
        for path in sources:
            rel = path.removeprefix(prefix)
            if rel.startswith("src/aitopsy/"):
                expected.add(rel.removeprefix("src/"))
            if rel.startswith("schemas/"):
                expected.add("aitopsy/" + rel)
        require(runtime == expected, "wheel and sdist package inventories differ")
        for name in sorted(runtime):
            rel = (
                name.removeprefix("aitopsy/")
                if name.startswith("aitopsy/schemas/")
                else "src/" + name
            )
            require(
                wz.read(name) == tz.extractfile(prefix + rel).read(), f"content differs: {name}"
            )
        example = tz.extractfile(prefix + "examples/offline_demo.py").read()
    with tempfile.TemporaryDirectory(prefix="aitopsy-check-") as tmp:
        demo = Path(tmp) / "offline_demo.py"
        demo.write_bytes(example)
        env = {k: os.environ[k] for k in ("PATH", "SYSTEMROOT", "WINDIR") if k in os.environ}
        env.update(HOME=tmp, USERPROFILE=tmp, TMPDIR=tmp, TEMP=tmp, TMP=tmp)
        completed = subprocess.run(
            [
                sys.executable,
                "-I",
                "-S",
                "-B",
                "-c",
                SMOKE,
                str(wheel.resolve()),
                version,
                "local" if local else "public",
                str(demo),
            ],
            cwd=tmp,
            env=env,
            check=True,
            stdout=subprocess.PIPE,
            timeout=90,
        )
        result = json.loads(completed.stdout)
        require(
            result.get("checks", 0) >= 18 and result["unaccounted"] == 0 and result["replayed"]
            and result["documents"] == 1,
            "unexpected smoke test result",
        )
    return {
        "version": version,
        "members_scanned": scanned,
        "demo": result,
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (wheel, sdist)},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", type=Path, default=Path("dist"))
    parser.add_argument("--local", action="store_true", help="expect a downstream local version")
    args = parser.parse_args()
    print(json.dumps(verify_pair(args.dist, local=args.local), indent=2))
