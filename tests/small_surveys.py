"""Small sealed surveys, surveyed for real, for the tests of stored records.

The four-taxon framework of ``tests/conftest.py`` (fixtures ``synthetic_spec``
and ``framework``) surveys in well under a second on the CPU engine.  The
helpers here run sealed legs of it through project files, so the default suite
can test sealing, verification, replay and the analysis functions on records it
makes itself.  The example data distributed with hifuku have tests of their
own, in ``tests/test_example_data.py``.
"""
from __future__ import annotations

from hifuku.batch import Batch, WorkSpec
from hifuku.survey_io import Survey, SurveyRun

#: A leg that runs its whole budget.
PARAMS = dict(cell=0.05, seed=0, force_full_run=True, logl_margin=50.0,
              n_iters=1000)


#: A leg whose QD-score rule halts it before its budget ends.  Coarse cells and
#: a narrow gate give the four-taxon chart a few dozen niches, which fill.
HALTING = dict(cell=1.0, seed=0, force_full_run=False, logl_margin=2.0,
               n_iters=20000, checkpoint_every=250, qd_tau=0.25)


def sealed_legs(spec, framework, path, n_legs, params=PARAMS, *, gene="gA",
                prefix="leg", device="cpu"):
    """``n_legs`` sealed legs of ``gene`` through the project file ``path``,
    each continuing the one before, and the survey.  Leg ``k`` is labeled
    ``f"{prefix}{k}"``."""
    for leg in range(1, n_legs + 1):
        survey = Survey.load(path) if path.exists() else None
        batch = Batch(framework=spec, label=f"{prefix}{leg}",
                      work=[WorkSpec(chart=0, genes=[gene],
                                     resume=f"{prefix}{leg - 1}" if leg > 1 else "")],
                      params=dict(params))
        run = SurveyRun.prepare(batch, framework, device=device, survey=survey)
        run.execute(run.tasks[0], monitor=False)
        if survey is None:
            Survey(framework=framework, runs=[run.finish()]).save(path)
        else:
            survey.append_run(path, run.finish())
    return Survey.load(path)
