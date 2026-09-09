"""Tests for the survey parameter dataclasses and their precedence rules."""
import dataclasses

import pytest

from hifuku import constants
from hifuku.params import AUTO, UNSET, ArchiveParams, GpuParams


def test_defaults_come_from_constants():
    p = ArchiveParams()
    # The cell is not among them: the width a survey needs falls as one over the
    # taxon count, so it comes from the chart and the gene rather than from a
    # constant.  See test_grid_bounds.
    assert p.cell == AUTO
    assert p.origin == 0.0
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


def test_the_gpu_extent_comes_from_the_chart():
    """The reachable part of a chart is bounded, so the allocation follows it."""
    assert GpuParams().extent == AUTO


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
        assert f.type in ("float", "int", "bool", "float | None", "int | str",
                          "float | str")


class TestASurveySizesItselfToTheDevice:
    """``n_walkers`` and ``checkpoint_every`` may be left to the engine.

    A backend that can measure what it holds writes ``"auto"`` into its capability
    defaults, and the driver asks it for a count before the run starts.  Until
    then the parameters carry the word rather than a number, so anything that
    reads a pass size from unfitted parameters is a mistake the object reports.
    """

    def test_auto_survives_resolve(self):
        p = ArchiveParams.resolve({"n_walkers": "auto",
                                   "checkpoint_every": "auto"})
        assert p.n_walkers == AUTO
        assert p.checkpoint_every == AUTO

    def test_the_word_is_read_whatever_its_case(self):
        assert ArchiveParams.resolve({"n_walkers": "AUTO"}).n_walkers == AUTO

    def test_an_explicit_count_wins_over_the_backend_default(self):
        """A plan file that names a count is law; the engine does not fit it."""
        p = ArchiveParams.resolve({"n_walkers": "auto"},
                                  {"n_walkers": 512, "cell": 0.02})
        assert p.n_walkers == 512
        assert not p.needs_fitting

    def test_a_word_that_is_not_auto_is_refused(self):
        with pytest.raises(ValueError, match="n_walkers"):
            ArchiveParams.resolve({"n_walkers": "many"})

    def test_unfitted_parameters_need_fitting(self):
        assert ArchiveParams.resolve({"n_walkers": "auto"}).needs_fitting
        assert ArchiveParams.resolve({"checkpoint_every": "auto"}).needs_fitting
        # The cell counts too, though the driver settles it rather than an
        # engine, because nothing may read a grid that is not decided.
        assert ArchiveParams().needs_fitting
        assert not ArchiveParams(cell=0.02).needs_fitting

    def test_a_pass_size_read_before_the_fit_is_refused(self):
        """Reading a shape that has not been decided would be a silent wrong answer."""
        p = ArchiveParams.resolve({"n_walkers": "auto"})
        with pytest.raises(ValueError, match="n_walkers"):
            p.variations_per_pass

    def test_a_cadence_read_before_the_fit_is_refused(self):
        p = ArchiveParams.resolve({"checkpoint_every": "auto"})
        with pytest.raises(ValueError, match="checkpoint_every"):
            p.passes_per_checkpoint


class TestTheCadenceFollowsTheWalkerCount:

    def _auto(self, **kw):
        # The cell is stated, because these tests are about what an engine
        # settles and the driver settles the cell before an engine sees it.
        base = dict(cell=0.02)
        base.update(kw)
        return ArchiveParams.resolve(
            {"n_walkers": "auto", "checkpoint_every": "auto"}, base)

    def test_fitting_replaces_both_words_with_numbers(self):
        p = self._auto().fitted(161)
        assert p.n_walkers == 161
        assert isinstance(p.checkpoint_every, int)
        assert not p.needs_fitting

    def test_the_cadence_holds_the_passes_per_checkpoint(self):
        """A fitted run keeps clear of the stale-parent limit at any size."""
        for walkers in (1, 7, 161, 512):
            p = self._auto().fitted(walkers)
            assert p.passes_per_checkpoint == constants.DEVICE_PASSES_PER_CHECKPOINT

    def test_the_tuned_count_reproduces_the_tuned_cadence(self):
        """Fitting a gene that fits gives it exactly the shape it always had."""
        p = self._auto().fitted(constants.ARCHIVE_WALK_M)
        assert p.checkpoint_every == constants.ARCHIVE_CHECKPOINT_EVERY

    def test_a_budget_too_short_to_halt_gets_a_finer_cadence(self):
        """A halt reads a trailing window, so the budget must hold one.

        At 20000 variations the tuned cadence of 4096 gives four checkpoints
        against a window of ten, and the survey cannot halt on saturation.
        """
        p = self._auto(n_iters=20000).fitted(512)
        assert p.checkpoint_every < constants.ARCHIVE_CHECKPOINT_EVERY
        assert p.n_iters // p.checkpoint_every >= p.gate_window

    def test_a_long_budget_keeps_the_walker_cadence(self):
        p = self._auto(n_iters=500000).fitted(161)
        assert p.checkpoint_every == 161 * constants.DEVICE_PASSES_PER_CHECKPOINT

    def test_the_cadence_never_falls_below_one_pass(self):
        """A checkpoint shorter than a pass would report a cadence it never keeps."""
        p = self._auto(n_iters=10).fitted(512)
        assert p.checkpoint_every >= p.variations_per_pass
        assert p.passes_per_checkpoint >= 1

    def test_a_full_run_keeps_the_walker_cadence(self):
        """Without a halt there is no window to fit, so only the walkers count."""
        p = self._auto(n_iters=20000, force_full_run=True).fitted(512)
        assert p.checkpoint_every == constants.ARCHIVE_CHECKPOINT_EVERY

    def test_an_explicit_cadence_is_left_alone(self):
        """Explicit is law: fitting the walkers does not overwrite a stated cadence."""
        p = ArchiveParams.resolve({"n_walkers": "auto"},
                                  {"checkpoint_every": 999}).fitted(161)
        assert p.checkpoint_every == 999
        assert p.n_walkers == 161

    def test_an_explicit_walker_count_is_left_alone(self):
        p = ArchiveParams.resolve({"checkpoint_every": "auto"},
                                  {"n_walkers": 64}).fitted(161)
        assert p.n_walkers == 64
        assert p.checkpoint_every == 64 * constants.DEVICE_PASSES_PER_CHECKPOINT

    def test_fitting_settled_parameters_changes_nothing(self):
        p = ArchiveParams()
        assert p.fitted(161) == p
