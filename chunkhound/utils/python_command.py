"""Build commands that run installed Python modules from a project directory."""

import sys


def python_module_command(module: str) -> list[str]:
    """Keep the project cwd for file access while loading installed modules.

    ``-P`` stops ``python -m`` from putting the working directory on
    ``sys.path``, so a daemon serving a ChunkHound checkout loads the
    installed package.
    """
    return [sys.executable, "-P", "-m", module]
