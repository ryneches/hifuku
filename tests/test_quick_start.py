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


@pytest.mark.parametrize("page, heading", [("README.md", "Quick start"),
                                           ("docs/index.md", "Quick start")])
def test_the_quick_start_commands_run(page, heading, tmp_path, monkeypatch, capsys):
    from hifuku import cli
    monkeypatch.chdir(ROOT)
    commands = [c for block in _blocks(_section(page, heading))
                for c in _commands(block)]
    assert commands and commands[0][1] == "run"
    for words in commands:
        args = [str(tmp_path / w) if w == "survey.h5" else w for w in words[1:]]
        if args[0] == "run":
            args += ["--device", "cpu"]
        try:
            cli.main(args)
        except SystemExit as stop:          # verify exits with its verdict
            assert stop.code == 0, words
    assert (tmp_path / "survey.h5").exists()


def test_the_python_quick_start_of_the_docs_runs(monkeypatch):
    monkeypatch.chdir(ROOT)
    (code,) = [b for b in _blocks(_section("docs/index.md", "Quick start"), "python")
               if "run_survey(" in b]
    space: dict = {}
    exec(compile(code, "docs/index.md", "exec"), space)
    assert space["archive"].n_filled > 0
