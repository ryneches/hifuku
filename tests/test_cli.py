"""Tests for the ``hifuku halt-replay`` command.

A record built here carries a hand-written history and landscape, sealed
again after the substitution, so the file a survey writes has known
checkpoints to score. :mod:`hifuku.halt` is tested on its own in
``tests/test_halt.py``; this file checks only that the command loads a file,
scores every record, and reports what it skipped.
"""
from __future__ import annotations

import numpy as np
import pytest

from conftest import make_record, make_run

from hifuku.cli import main
from hifuku.constants import LANDSCAPE_QUANTILES
from hifuku.landscape import landscape_row
from hifuku.seal import seal_record
from hifuku.survey_io import Survey


def _row(floor, values):
    values = np.asarray(values, float)
    ij = np.stack([np.arange(len(values)), np.zeros(len(values), int)], axis=1)
    return landscape_row(ij, values, floor)


def _settled_record(framework, gene, n_checkpoints):
    """A sealed record whose elites stop changing after the first checkpoint."""
    variations = np.array([100.0 * 2 ** k for k in range(n_checkpoints)])
    history = np.zeros((n_checkpoints, 5))
    history[:, 0] = variations
    values = [-10.0 + 0.1 * k for k in range(5)]
    landscape = np.stack([_row(-20.0, values) for _ in range(n_checkpoints)])
    record = make_record(framework, gene)
    record.history = history
    record.landscape = landscape
    seal_record(record, framework)
    return record


def test_halt_replay_scores_a_record_with_four_checkpoints(
        framework, tmp_path, capsys):
    record = _settled_record(framework, "gA", 4)
    path = tmp_path / "p.h5"
    Survey(framework=framework, runs=[make_run(framework, "run1", [record])]) \
        .save(path)

    main(["halt-replay", str(path), "--eps", "0.1", "--alpha", "0.1",
          "--ratio", "1.0"])

    out = capsys.readouterr().out
    assert "run1:gA:0" in out
    assert "4 checkpoints, 1 settings" in out
    assert f"{path}: 1 records, 1 scored, 0 with fewer than four checkpoints" \
        in out


def test_halt_replay_skips_a_record_with_too_few_checkpoints(
        framework, tmp_path, capsys):
    record = _settled_record(framework, "gA", 2)
    path = tmp_path / "p.h5"
    Survey(framework=framework, runs=[make_run(framework, "run1", [record])]) \
        .save(path)

    main(["halt-replay", str(path)])

    out = capsys.readouterr().out
    assert "run1:gA:0" not in out
    assert f"{path}: 1 records, 0 scored, 1 with fewer than four checkpoints" \
        in out


def test_halt_replay_counts_a_record_with_no_landscape_on_its_own(capsys):
    from pathlib import Path
    path = Path(__file__).parent / "data" / "schema11_record.h5"

    main(["halt-replay", str(path)])

    out = capsys.readouterr().out
    assert (f"{path}: 1 records, 0 scored, 0 with fewer than four "
            f"checkpoints, 1 with no landscape") in out


def test_halt_replay_uses_the_default_grid_when_no_flags_are_given(
        framework, tmp_path, capsys):
    from hifuku.constants import (HALT_REPLAY_ALPHAS, HALT_REPLAY_EPS_SHARES,
                                  HALT_REPLAY_RATIOS)
    record = _settled_record(framework, "gA", 4)
    path = tmp_path / "p.h5"
    Survey(framework=framework, runs=[make_run(framework, "run1", [record])]) \
        .save(path)

    main(["halt-replay", str(path)])

    n_settings = (len(HALT_REPLAY_EPS_SHARES) * len(HALT_REPLAY_ALPHAS)
                 * len(HALT_REPLAY_RATIOS))
    out = capsys.readouterr().out
    assert f"4 checkpoints, {n_settings} settings" in out


def test_halt_replay_fails_on_a_missing_file(tmp_path, capsys):
    missing = tmp_path / "nope.h5"
    with pytest.raises(SystemExit) as stop:
        main(["halt-replay", str(missing)])
    assert stop.value.code == 1
    captured = capsys.readouterr()
    assert "error" in captured.out + captured.err
