"""The closing call reports the shoreline of a survey run on the device.

CUDA required; skipped otherwise.
"""
import pytest

from hifuku.batch import Batch, WorkSpec
from hifuku.framework import Framework
from hifuku.survey_io import SurveyRun

try:
    from numba import cuda
    _CUDA = cuda.is_available()
except Exception:
    _CUDA = False


@pytest.mark.skipif(not _CUDA, reason="CUDA required")
def test_the_device_survey_log_closes_with_the_shoreline(synthetic_spec,
                                                         capsys):
    framework = Framework.build(synthetic_spec)
    batch = Batch(framework=synthetic_spec, label="gpu",
                  work=[WorkSpec(chart=0, genes=["gA"])],
                  params={"n_iters": 2000, "converge": False}, gpu_params={})
    run = SurveyRun.prepare(batch, framework, device="cuda")
    record = run.execute(run.tasks[0], monitor=None)
    err = capsys.readouterr().err.splitlines()
    print("closing line:", err[-1])
    assert err[-1].startswith("  shorelines close below z = ")
    assert not hasattr(record, "shoreline")
