"""aitopsy: accounted forensic extraction of AI chat history into knowledge and QoL upgrades.

The base package is standard-library only. Public surface:

* :mod:`aitopsy.errors` - typed errors with deterministic exit codes
* :mod:`aitopsy.paths` / :mod:`aitopsy.config` - state locations and typed config
* :mod:`aitopsy.domain` - frozen domain contracts and plugin ABIs
* :mod:`aitopsy.board` - the SQLite WAL blackboard
"""

from aitopsy.config import AitopsyConfig, load_config
from aitopsy.errors import AitopsyError, ExitCode, exit_code_for
from aitopsy.paths import AppPaths, resolve_paths

__version__ = "0.4.0"

__all__ = [
    "AitopsyConfig",
    "AitopsyError",
    "AppPaths",
    "ExitCode",
    "__version__",
    "exit_code_for",
    "load_config",
    "resolve_paths",
]
