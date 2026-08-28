"""Tests for the survey parameter dataclasses and their precedence rules."""
import dataclasses

import pytest

from hifuku import constants
from hifuku.params import UNSET, ArchiveParams, GpuParams


def test_defaults_come_from_constants():
    p = ArchiveParams()
    assert p.cell == constants.ARCHIVE_CELL
    assert p.n_iters == constants.ARCHIVE_N_ITERS
    assert p.gate_window == constants.ARCHIVE_GATE_WINDOW
    assert p.coverage_eps == constants.ARCHIVE_COVERAGE_EPS
    assert p.precision_eps == constants.ARCHIVE_PRECISION_EPS
    assert p.checkpoint_every == constants.ARCHIVE_CHECKPOINT_EVERY
    assert p.n_walkers == constants.ARCHIVE_WALK_M
    assert p.walk_steps == constants.ARCHIVE_WALK_K
    # The gate scales with the alignment by default, so the fixed margin is
    # unset and the coefficient carries it.
    assert p.logl_margin is None
    assert p.logl_margin_coeff == constants.ARCHIVE_LOGL_MARGIN_COEFF


def test_gpu_defaults_come_from_constants():
    assert GpuParams().extent == constants.ARCHIVE_GPU_EXTENT


def test_resolve_without_layers_gives_the_defaults():
    assert ArchiveParams.resolve() == ArchiveParams()


def test_backend_defaults_override_the_constants():
    p = ArchiveParams.resolve({"n_walkers": 1, "checkpoint_every": 500})
    assert p.n_walkers == 1
    assert p.checkpoint_every == 500
    assert p.n_iters == constants.ARCHIVE_N_ITERS


def test_a_later_layer_overrides_an_earlier_one():
    backend = {"n_walkers": 1, "checkpoint_every": 500}
    plan = {"checkpoint_every": 4096}
    p = ArchiveParams.resolve(backend, plan)
    assert p.checkpoint_every == 4096
    assert p.n_walkers == 1


def test_a_flag_layer_overrides_a_plan_layer():
    backend = {"n_walkers": 1}
    plan = {"n_iters": 1000}
    flags = {"n_iters": 200}
    p = ArchiveParams.resolve(backend, plan, flags)
    assert p.n_iters == 200
    assert p.n_walkers == 1


def test_resolve_ignores_an_unset_value_in_a_layer():
    """A command-line layer holds UNSET for each flag the user did not give."""
    p = ArchiveParams.resolve({"n_iters": 1000}, {"n_iters": UNSET})
    assert p.n_iters == 1000


def test_resolve_treats_none_as_a_real_value():
    """None turns the log-likelihood gate off, so a layer must be able to set it."""
    p = ArchiveParams.resolve({"logl_margin": 100.0}, {"logl_margin": None})
    assert p.logl_margin is None


def test_an_optional_field_accepts_the_string_none():
    """TOML has no null, so a plan file spells the gate off as "none"."""
    p = ArchiveParams.resolve({"logl_margin": "none", "logl_floor": -5000.0})
    assert p.logl_margin is None
    assert p.logl_floor == -5000.0


def test_an_optional_field_still_accepts_a_number_as_a_string():
    assert ArchiveParams.resolve({"logl_margin": "42.5"}).logl_margin == 42.5


def test_resolve_rejects_an_unknown_field_name():
    with pytest.raises(ValueError, match="n_walker"):
        ArchiveParams.resolve({"n_walker": 4})


def test_logl_margin_and_logl_floor_are_mutually_exclusive():
    with pytest.raises(ValueError, match="logl_margin"):
        ArchiveParams(logl_margin=100.0, logl_floor=-5000.0)


def test_logl_floor_alone_is_accepted():
    p = ArchiveParams(logl_margin=None, logl_floor=-5000.0)
    assert p.logl_floor == -5000.0


@pytest.mark.parametrize(
    "field", ["n_walkers", "walk_steps", "checkpoint_every", "gate_window"])
def test_count_fields_must_be_positive(field):
    with pytest.raises(ValueError, match=field):
        ArchiveParams(**{field: 0})


def test_variations_per_pass_is_the_walker_batch_size():
    p = ArchiveParams(n_walkers=512, walk_steps=2)
    assert p.variations_per_pass == 1024


def test_passes_per_checkpoint_divides_the_cadence_by_the_batch():
    """The GPU stream chunk and the CPU inner loop use the same count."""
    p = ArchiveParams(checkpoint_every=4096, n_walkers=512, walk_steps=1)
    assert p.passes_per_checkpoint == 8


def test_passes_per_checkpoint_is_at_least_one():
    p = ArchiveParams(checkpoint_every=100, n_walkers=512, walk_steps=1)
    assert p.passes_per_checkpoint == 1


def test_single_walker_makes_the_cadence_the_pass_count():
    """The single-walker mode used for cross-engine comparison."""
    p = ArchiveParams(checkpoint_every=500, n_walkers=1, walk_steps=1)
    assert p.passes_per_checkpoint == 500


def test_params_are_frozen():
    p = ArchiveParams()
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.n_iters = 5


def test_every_field_is_a_plain_data_field():
    """The command-line surface is generated from ``fields()``.

    A bookkeeping field would become a flag that controls nothing.  This is the
    failure that made ``gate_window`` dead on the GPU path.
    """
    for f in dataclasses.fields(ArchiveParams):
        assert not f.name.startswith("_")
        assert f.type in ("float", "int", "bool", "float | None")
