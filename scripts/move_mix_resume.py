"""Report which segments of one move-mix survey a project file already holds.

scripts/move_mix.sh --resume calls this once for each project file that
already exists.  The file holds one replicate survey, run in segments labeled
<stem>-L1, <stem>-L2, ... and, after the survey stops, <stem>-P1, <stem>-P2,
...  where <stem> is the file name without .h5.

The file is accepted only if all of these hold:

- Every digest and seal in it checks (Survey.verify).  A run cut off while it
  was being appended fails here.
- Its framework is the one framework.toml describes (Framework.check_spec).
- Every run is labeled <stem>-L<k> or <stem>-P<k>, the L and the P indices each
  run 1, 2, ... without a gap, no L follows a halted L, and there are at most
  max_segments L runs and post_segments P runs.  A P run needs the L runs to
  have stopped: at a halt or at max_segments.
- Each run surveys the expected gene once, with the parameters the script would
  give it.  force_full_run is false for an L run and true for a P run.
- Each run continues the one before it in the script's order: L1 starts ab
  initio, L<k> continues L<k-1>, P1 continues the last L, P<k> continues
  P<k-1>.  The link is the parent seal, so it holds by construction rather than
  by name.

On success it prints one line per run present, in the script's order:
"<label> <converged>".  On any failure it prints the reason to stderr and exits
with status 2.  It reads the file and writes nothing.

Usage:
    move_mix_resume.py PROJECT FRAMEWORK_TOML GENE MAX_SEGMENTS POST_SEGMENTS \
        key=value ...

The key=value pairs are the expected run parameters: n_iters, walk_steps,
seed, p_move_spr, p_move_nni, p_move_slide, p_move_scale, qd_tau, and
n_walkers and checkpoint_every unless they are "auto".
"""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path

from hifuku.digest import AB_INITIO
from hifuku.framework import FrameworkSpec
from hifuku.survey_io import Survey

_FLOATS = ("p_move_spr", "p_move_nni", "p_move_slide", "p_move_scale", "qd_tau")


def _fail(project, message):
    print(f"error: {project}: {message}", file=sys.stderr)
    sys.exit(2)


def _expected(pairs):
    out = {}
    for pair in pairs:
        key, _, value = pair.partition("=")
        if value == "auto":
            continue
        out[key] = float(value) if key in _FLOATS else int(value)
    return out


def main(argv):
    project, toml, gene, max_segments, post_segments, *pairs = argv
    max_segments, post_segments = int(max_segments), int(post_segments)
    expected = _expected(pairs)
    stem = Path(project).stem

    try:
        survey = Survey.load(project, verify=False)
    except (ValueError, KeyError, OSError) as exc:
        _fail(project, f"cannot be read: {exc}")
    problems = survey.verify()
    if problems:
        _fail(project, "fails verification: " + "; ".join(map(str, problems)))
    try:
        survey.framework.check_spec(FrameworkSpec.from_toml(toml))
    except ValueError as exc:
        _fail(project, f"its framework is not the one in {toml}: {exc}")

    pattern = re.compile(rf"^{re.escape(stem)}-([LP])([0-9]+)$")
    found = {"L": {}, "P": {}}
    for run in survey.runs:
        match = pattern.match(run.label or "")
        if match is None:
            _fail(project, f"holds a run labeled {run.label!r}, which this "
                           "script does not make")
        found[match.group(1)][int(match.group(2))] = run

    order = []
    for kind, cap in (("L", max_segments), ("P", post_segments)):
        indices = sorted(found[kind])
        if indices != list(range(1, len(indices) + 1)):
            _fail(project, f"its {kind} segments are {indices}, not 1 to "
                           f"{len(indices)} without a gap")
        if len(indices) > cap:
            _fail(project, f"holds {len(indices)} {kind} segments and the "
                           f"settings allow {cap}")
        order += [(kind, k, found[kind][k]) for k in indices]

    previous_seal = None
    stopped = False
    for kind, k, run in order:
        label = run.label
        if len(run.surveys) != 1:
            _fail(project, f"{label} holds {len(run.surveys)} surveys, not 1")
        record = run.surveys[0]
        if not record.sealed:
            _fail(project, f"{label} is not sealed")
        if record.gene != gene:
            _fail(project, f"{label} surveys {record.gene!r}, not {gene!r}")
        if kind == "L" and stopped:
            _fail(project, f"{label} follows a segment that halted")
        if kind == "P" and k == 1 and not stopped:
            _fail(project, f"{label} starts the post-stop segments, but the "
                           "L segments neither halted nor reached the cap")

        want = dict(expected, force_full_run=(kind == "P"))
        for key, value in want.items():
            got = record.params.get(key)
            same = (math.isclose(got, value, rel_tol=0.0, abs_tol=1e-12)
                    if isinstance(value, float) and got is not None
                    else got == value)
            if not same:
                _fail(project, f"{label} has {key} = {got!r} and this launch "
                               f"would give {value!r}")

        if previous_seal is None:
            if record.parent != AB_INITIO:
                _fail(project, f"{label} continues another run, and the first "
                               "segment starts ab initio")
        elif record.parent_seal != previous_seal:
            _fail(project, f"{label} does not continue the segment before it")
        previous_seal = record.seal

        if kind == "L":
            stopped = bool(record.converged) or k == max_segments
        print(f"{label} {bool(record.converged)}")


if __name__ == "__main__":
    main(sys.argv[1:])
