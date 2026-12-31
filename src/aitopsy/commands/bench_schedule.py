"""``aitopsy bench --canary`` and ``aitopsy schedule install|uninstall|status``.

``schedule`` only ever writes inside ``<state_dir>/schedules``: it renders a
systemd user timer, a launchd plist, a Windows Task Scheduler XML document, or
a cron line for the incremental runner, records their digests in
``schedule.json``, and returns the exact activation commands for the user (or
their agent, with consent) to run. It never edits host crontabs or unit dirs.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any
from xml.sax.saxutils import escape

from aitopsy.commands._common import as_result, atomic_write_text, require
from aitopsy.config import InferenceConfig
from aitopsy.errors import UsageError

if TYPE_CHECKING:  # pragma: no cover
    from aitopsy.cli import CommandContext

LABEL = "io.github.aitopsy.runner"
CADENCES = ("nightly", "weekly")
FLAVORS = ("systemd", "launchd", "windows", "cron")
MANIFEST = "schedule.json"
_BOOT = "import sys; from aitopsy.cli import main; sys.exit(main())"


def run_bench(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    resolve = require("aitopsy.inference", "resolve_inference_backend", command="bench")
    benchmark = require("aitopsy.inference", "benchmark_backend", command="bench")
    config = ctx.config
    override = getattr(args, "backend", None)
    if override:
        modes = InferenceConfig.CHOICES["mode"]
        if override not in modes:
            raise UsageError(f"--backend must be one of {', '.join(modes)}")
        inference = dataclasses.replace(config.inference, mode=override)
        config = dataclasses.replace(config, inference=inference)
    backend = resolve(config, ctx.paths)
    return as_result(benchmark(backend, canary=bool(args.canary)), "benchmark")


# -- schedule ---------------------------------------------------------------------------
def default_flavor(platform: str | None = None) -> str:
    plat = platform or sys.platform
    if plat.startswith("win"):
        return "windows"
    if plat == "darwin":
        return "launchd"
    return "systemd"


def runner_argv(ctx: CommandContext) -> list[str]:
    exe = shutil.which("aitopsy")
    base = [exe] if exe else [sys.executable, "-c", _BOOT]
    context = ["--state-dir", str(ctx.paths.state_dir)]
    if ctx.config.source_path:  # keep the explicit --config the schedule was installed with
        context += ["--config", str(ctx.config.source_path)]
    return [*base, "run", "--incremental", "--json", *context]


def render(flavor: str, argv: list[str], cadence: str) -> dict[str, str]:
    """Return ``{filename: content}`` for one scheduler flavor."""
    weekly = cadence == "weekly"
    if flavor == "systemd":
        exec_line = " ".join(shlex.quote(a) for a in argv)
        calendar = "Sun *-*-* 03:00:00" if weekly else "*-*-* 03:00:00"
        return {
            "aitopsy.service": "[Unit]\nDescription=aitopsy incremental runner\n\n"
            f"[Service]\nType=oneshot\nExecStart={exec_line}\n",
            "aitopsy.timer": "[Unit]\nDescription=aitopsy schedule\n\n"
            f"[Timer]\nOnCalendar={calendar}\nPersistent=true\n\n"
            "[Install]\nWantedBy=timers.target\n",
        }
    if flavor == "launchd":
        args_xml = "".join(f"<string>{escape(a)}</string>" for a in argv)
        weekday = "<key>Weekday</key><integer>0</integer>" if weekly else ""
        return {
            f"{LABEL}.plist": '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<plist version="1.0"><dict>'
            f"<key>Label</key><string>{LABEL}</string>"
            f"<key>ProgramArguments</key><array>{args_xml}</array>"
            "<key>StartCalendarInterval</key><dict><key>Hour</key><integer>3</integer>"
            f"<key>Minute</key><integer>0</integer>{weekday}</dict>"
            "</dict></plist>\n",
        }
    if flavor == "windows":
        trigger = (
            "<ScheduleByWeek><DaysOfWeek><Sunday/></DaysOfWeek><WeeksInterval>1</WeeksInterval>"
            "</ScheduleByWeek>"
            if weekly
            else "<ScheduleByDay><DaysInterval>1</DaysInterval></ScheduleByDay>"
        )
        cmd_args = " ".join(f'"{a}"' if " " in a else a for a in argv[1:])
        return {
            "aitopsy-task.xml": '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">'
            "<Triggers><CalendarTrigger><StartBoundary>2000-01-01T03:00:00</StartBoundary>"
            f"{trigger}</CalendarTrigger></Triggers>"
            "<Settings><MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy></Settings>"
            f"<Actions><Exec><Command>{escape(argv[0])}</Command>"
            f"<Arguments>{escape(cmd_args)}</Arguments></Exec></Actions></Task>\n",
        }
    if flavor == "cron":
        spec = "0 3 * * 0" if weekly else "0 3 * * *"
        return {"aitopsy.cron": f"{spec} {' '.join(shlex.quote(a) for a in argv)}\n"}
    raise UsageError(f"unknown schedule flavor {flavor!r}", details={"allowed": list(FLAVORS)})


def activation_commands(flavor: str, directory: Path) -> list[str]:
    if flavor == "systemd":
        return [
            f"cp {directory / 'aitopsy.service'} {directory / 'aitopsy.timer'} "
            "~/.config/systemd/user/",
            "systemctl --user daemon-reload",
            "systemctl --user enable --now aitopsy.timer",
        ]
    if flavor == "launchd":
        plist = directory / f"{LABEL}.plist"
        return [
            f"cp {plist} ~/Library/LaunchAgents/",
            f"launchctl load ~/Library/LaunchAgents/{LABEL}.plist",
        ]
    if flavor == "windows":
        return [f'schtasks /Create /TN aitopsy /XML "{directory / "aitopsy-task.xml"}"']
    return [f"(crontab -l 2>/dev/null; cat {directory / 'aitopsy.cron'}) | crontab -"]


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def schedule_dir(ctx: CommandContext) -> Path:
    return ctx.paths.state_dir / "schedules"


def schedule_summary(directory: Path) -> dict[str, Any]:
    """Distinguish a generated spec from any active user timers, including external ones."""
    summary = {"installed": (directory / MANIFEST).is_file(), "host_active": None,
               "host_units": []}
    if not sys.platform.startswith("linux"):
        return summary
    try:
        unit_dir = Path.home() / ".config" / "systemd" / "user"
        units = sorted(p.name for p in unit_dir.glob("aitopsy*.timer") if p.is_file())
        summary["host_units"] = units
        if units:
            check = subprocess.run(
                ["systemctl", "--user", "is-active", *units], timeout=1.5,
                capture_output=True, check=False,
            )
            # is-active succeeds if any listed unit is active. A missing bus is unknown.
            if check.returncode in (0, 3):
                summary["host_active"] = check.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        pass
    return summary


def _status(directory: Path) -> dict[str, Any]:
    manifest_path = directory / MANIFEST
    summary = schedule_summary(directory)
    if not summary["installed"]:
        return {**summary, "directory": str(directory)}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = {}
    for name, digest in manifest.get("files", {}).items():
        path = directory / name
        current = _digest(path.read_text(encoding="utf-8")) if path.is_file() else None
        files[name] = {"present": current is not None, "valid": current == digest}
    valid = bool(files) and all(f["valid"] for f in files.values())
    return {
        **manifest,
        **summary,
        "valid": valid,
        "directory": str(directory),
        "file_status": files,
    }


def run_schedule(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    directory = schedule_dir(ctx)
    if args.action == "status":
        return _status(directory)
    if args.action == "uninstall":
        removed: list[str] = []
        manifest_path = directory / MANIFEST
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            for name in [*manifest.get("files", {}), MANIFEST]:
                target = directory / Path(name).name  # never leave the schedules dir
                if target.is_file():
                    target.unlink()
                    removed.append(target.name)
        return {
            "installed": False,
            "host_active": None,
            "removed": removed,
            "directory": str(directory),
            "note": "deactivate any host scheduler entry you enabled manually",
        }
    flavor = getattr(args, "flavor", None) or default_flavor()
    cadence = getattr(args, "cadence", None) or "weekly"
    if cadence not in CADENCES:
        raise UsageError(f"--cadence must be one of {', '.join(CADENCES)}")
    rendered = render(flavor, runner_argv(ctx), cadence)
    for name, text in rendered.items():
        atomic_write_text(directory / name, text)
    manifest = {
        "flavor": flavor,
        "cadence": cadence,
        "files": {name: _digest(text) for name, text in rendered.items()},
        "activation_commands": activation_commands(flavor, directory),
    }
    atomic_write_text(directory / MANIFEST, json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    result = _status(directory)
    result["message"] = "schedule files generated; run activation_commands to enable"
    return result


__all__ = [
    "FLAVORS",
    "activation_commands",
    "default_flavor",
    "render",
    "run_bench",
    "run_schedule",
    "runner_argv",
    "schedule_summary",
]
