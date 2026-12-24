"""What every study driver shares: a run of a step, and how it is recorded.

A driver (``studies/<name>/build.py``) imports this module and sets its own
paths and steps.  A step makes a :class:`Run`, runs its commands through it,
and finishes it:

- the run is built in ``results_<step>/<UTC time>.partial`` and renamed to
  ``results_<step>/<UTC time>`` when the step is complete, so a partial run is
  never taken for a full one, and a run is never overwritten;
- the run folder holds the settings of the step (``settings.json``), the
  commit and tracked changes of the checkout (``code.txt``) and every command
  with its output (``run.log``);
- every command imports hifuku from this checkout's ``src/``, whatever is
  installed, so the code that runs is the commit in ``code.txt``, and a path
  in a command is written relative to the run folder;
- a failed command stops the driver with a message and a non-zero status,
  and leaves the ``.partial`` folder for inspection.
"""
from __future__ import annotations

import datetime
import json
import os
import subprocess
import sys
from pathlib import Path

#: The repository root.
ROOT = Path(__file__).resolve().parents[1]


def now() -> str:
    """The UTC time that names a run."""
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def fail(message: str) -> None:
    """Stop with a message and a non-zero status."""
    print(f"{Path(sys.argv[0]).name}: {message}", file=sys.stderr)
    sys.exit(1)


def code_record() -> str:
    """The commit of the checkout and its tracked changes."""
    def git(*args):
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True,
                              text=True, check=True).stdout
    return (f"commit {git('rev-parse', 'HEAD').strip()}\ntracked changes:\n"
            + git("status", "--porcelain", "--untracked-files=no"))


def tool_version(*command: str) -> str:
    """The first line a tool prints for its version, or "unknown"."""
    try:
        done = subprocess.run(list(command), capture_output=True, text=True)
    except OSError:
        return "unknown"
    lines = done.stdout.strip().splitlines()
    return lines[0] if done.returncode == 0 and lines else "unknown"


def hifuku(*args) -> list:
    """The hifuku command line of the Python that runs the driver."""
    return [sys.executable, "-m", "hifuku.cli", *args]


def shown(path: Path) -> str:
    """A path as a message gives it: from the repository root when it is
    inside the checkout, and in full when it is not, as for a run written
    from a worktree into another checkout."""
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def named_run(study: Path, step: str, name: str) -> Path:
    """A complete run of one step of a study, by name."""
    path = study / f"results_{step}" / name
    if not path.is_dir():
        fail(f"no complete run {shown(path)}")
    return path


class Run:
    """A new run of one step of a study."""

    def __init__(self, study: Path, step: str, settings: dict):
        self.name = now()
        self.final = study / f"results_{step}" / self.name
        self.path = self.final.with_name(self.name + ".partial")
        if self.final.exists() or self.path.exists():
            fail(f"{shown(self.final)} exists; runs are never overwritten")
        self.path.mkdir(parents=True)
        (self.path / "code.txt").write_text(code_record())
        (self.path / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
        self.log = open(self.path / "run.log", "w")

    def run(self, *command, cwd=None) -> None:
        """Run one command in the run folder, log it, and stop if it fails."""
        command = [os.path.relpath(c, self.path) if isinstance(c, Path) else str(c)
                   for c in command]
        self.log.write("$ " + " ".join(command) + "\n")
        self.log.flush()
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(
            [str(ROOT / "src")] + [p for p in [os.environ.get("PYTHONPATH")] if p]))
        done = subprocess.run(command, cwd=cwd or self.path, stdout=self.log,
                              stderr=subprocess.STDOUT, env=env)
        if done.returncode != 0:
            fail(f"{' '.join(command)} failed with status {done.returncode}; "
                 f"see {shown(self.path / 'run.log')}")

    def finish(self) -> str:
        """Rename the run to its final name, and return the name."""
        self.log.close()
        self.path.rename(self.final)
        print(shown(self.final))
        return self.name
