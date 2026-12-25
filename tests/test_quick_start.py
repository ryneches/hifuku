"""The quick starts of the README and the docs home page run as written.

Each one is read from its page, so a moved dataset or a renamed function
fails here rather than in front of a new user.
"""
import re
import shlex
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _section(page: str, heading: str) -> str:
    text = (ROOT / page).read_text()
    start = text.index(f"## {heading}\n")
    end = text.find("\n## ", start + 1)
    return text[start:end if end > 0 else None]


def _blocks(section: str, language: str = "") -> list:
    return re.findall(rf"```{language}\n(.*?)```", section, flags=re.S)


def _commands(block: str) -> list:
    """The hifuku commands of a shell block, with continuation lines joined
    and the block's variable assignments (``NAME=value``) substituted."""
    joined = block.replace("\\\n", " ")
    names, commands = {}, []
    for line in joined.splitlines():
        if m := re.fullmatch(r"\s*([A-Z_]+)=(\S+)\s*", line):
            names[m[1]] = m[2]
        elif line.strip().startswith("hifuku "):
            line = re.sub(r"\$([A-Z_]+)", lambda v: names[v[1]], line)
            commands.append(shlex.split(line))
    return commands


#: The pages whose quick start runs hifuku commands.
_PAGES = ("README.md", "docs/index.md")

#: The survey length of the default tests.  A page goes out of date in the
#: names of its commands, flags, datasets and files, not in the survey budget,
#: so a short survey finds the same faults.  The docs_full cases run the
#: budget that the pages document.
_SHORT_SURVEY = 1500

_BUDGETS = [
    # A short survey is too short for the QD-score halt rule, and the survey
    # says so.  Those warnings are about the budget that the test sets.
    pytest.param("short", marks=[
        pytest.mark.filterwarnings("ignore:this budget gives:RuntimeWarning"),
        pytest.mark.filterwarnings("ignore:The growth of the QD-score:RuntimeWarning")]),
    pytest.param("documented", marks=pytest.mark.docs_full)]


@pytest.mark.parametrize("budget", _BUDGETS)
def test_the_quick_start_commands_run(budget, tmp_path, monkeypatch, capsys):
    """The hifuku commands of the quick start of each page, run once.

    The pages run the same survey of the same three genes, and the README
    also verifies the file.  Each distinct command runs once, in the order of
    the pages.
    """
    from hifuku import cli
    monkeypatch.chdir(ROOT)
    pages = {page: [c for block in _blocks(_section(page, "Quick start"))
                    for c in _commands(block)] for page in _PAGES}
    commands: list = []
    for page, listed in pages.items():
        assert listed and listed[0][1] == "run", page
        commands += [c for c in listed if c not in commands]
    for words in commands:
        args = [str(tmp_path / w) if w == "survey.h5" else w for w in words[1:]]
        if args[0] == "run":
            args += ["--device", "cpu"]
            if budget == "short":
                args += ["--n-iters", str(_SHORT_SURVEY)]
        try:
            cli.main(args)
        except SystemExit as stop:          # verify exits with its verdict
            assert stop.code == 0, words
    assert (tmp_path / "survey.h5").exists()


@pytest.mark.parametrize("budget", _BUDGETS)
def test_the_python_quick_start_of_the_docs_runs(budget, monkeypatch):
    import functools

    import hifuku.gpu_backend
    import hifuku.params
    from hifuku.cpu_backend import CpuBackend
    from numba import cuda
    monkeypatch.chdir(ROOT)
    # The block runs the CUDA engine.  On a machine without CUDA it runs on
    # the CPU engine instead.  The block imports CudaBackend when it runs, so
    # it gets this one.
    if not cuda.is_available():
        monkeypatch.setattr(hifuku.gpu_backend, "CudaBackend", CpuBackend)
    if budget == "short":
        # The block imports ArchiveParams from hifuku.params when it runs, so
        # it gets this one, which sets the survey length.
        monkeypatch.setattr(hifuku.params, "ArchiveParams", functools.partial(
            hifuku.params.ArchiveParams, n_iters=_SHORT_SURVEY))
    (code,) = [b for b in _blocks(_section("docs/index.md", "Quick start"), "python")
               if "run_survey(" in b]
    space: dict = {}
    exec(compile(code, "docs/index.md", "exec"), space)
    assert space["archive"].n_filled > 0
