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
    assert p.halt_rule == constants.HALT_RULE_DEFAULT
    assert p.qd_tau == constants.HALT_QD_TAU
    assert p.rate_window == constants.HALT_RATE_WINDOW
    assert p.rate_coverage_eps == constants.HALT_RATE_COVERAGE_EPS
    assert p.rate_precision_eps == constants.HALT_RATE_PRECISION_EPS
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


@pytest.mark.parametrize("legacy,current", [
    ("gate_window", "rate_window"),
    ("coverage_eps", "rate_coverage_eps"),
    ("precision_eps", "rate_precision_eps")])
def test_resolve_names_the_current_field_of_a_legacy_name(legacy, current):
    with pytest.raises(ValueError, match=f"{legacy} is {current}"):
        ArchiveParams.resolve({legacy: 5})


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
    "field", ["n_walkers", "walk_steps", "checkpoint_every", "rate_window"])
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
    failure that leaves a halt parameter with no effect on one engine.
    """
    for f in dataclasses.fields(ArchiveParams):
        assert not f.name.startswith("_")
        assert f.type in ("float", "int", "bool", "str", "float | None",
                          "int | str", "float | str")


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
        p = self._auto(n_iters=20000, halt_rule="rate").fitted(512)
        assert p.checkpoint_every < constants.ARCHIVE_CHECKPOINT_EVERY
        assert p.n_iters // p.checkpoint_every >= p.rate_window

    def test_the_qd_score_rule_leaves_room_for_its_checkpoints(self):
        """Under the QD-score rule the budget holds a fixed count of checkpoints."""
        p = self._auto(n_iters=20000).fitted(512)
        assert p.halt_rule == "qd_score"
        assert p.checkpoint_every == 20000 // constants.HALT_QD_MIN_CHECKPOINTS
        assert p.n_iters // p.checkpoint_every >= constants.HALT_QD_MIN_CHECKPOINTS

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


class TestTheMoveFrequenciesAreOneDistribution:
    """The four moves a walk step can take, and how often it takes each.

    They are refused unless they sum to one. A survey that walked under a mix
    summing to something else would take one move less or more often than the
    caller wrote, and nothing downstream would say so.
    """

    def test_the_defaults_come_from_the_constants(self):
        p = ArchiveParams()
        assert p.p_move_spr == constants.P_MOVE_SPR
        assert p.p_move_nni == constants.P_MOVE_NNI
        assert p.p_move_slide == constants.P_MOVE_SLIDE
        assert p.p_move_scale == constants.P_MOVE_SCALE

    def test_the_default_mix_sums_to_one(self):
        p = ArchiveParams()
        total = (p.p_move_spr + p.p_move_nni + p.p_move_slide + p.p_move_scale)
        assert total == pytest.approx(1.0)

    def test_a_mix_that_sums_high_is_refused(self):
        with pytest.raises(ValueError, match="sum to 1"):
            ArchiveParams(p_move_spr=0.5, p_move_nni=0.5, p_move_slide=0.5,
                          p_move_scale=0.5)

    def test_a_mix_that_sums_low_is_refused(self):
        with pytest.raises(ValueError, match="sum to 1"):
            ArchiveParams(p_move_spr=0.1, p_move_nni=0.1, p_move_slide=0.1,
                          p_move_scale=0.1)

    def test_setting_one_frequency_alone_is_refused(self):
        """Raising one move means lowering another, and the caller says which.

        This is the mistake the check exists for. Naming one frequency reads as
        a complete instruction and is not one.
        """
        with pytest.raises(ValueError, match="sum to 1"):
            ArchiveParams(p_move_nni=0.55)

    def test_a_negative_frequency_is_refused(self):
        """Negatives can cancel to one, so the sum alone does not catch them."""
        with pytest.raises(ValueError, match="cannot be negative"):
            ArchiveParams(p_move_spr=-0.1, p_move_nni=0.35, p_move_slide=0.6,
                          p_move_scale=0.15)

    def test_the_refusal_states_what_was_asked_for(self):
        """A caller reading the message can see which number to change."""
        with pytest.raises(ValueError) as excinfo:
            ArchiveParams(p_move_nni=0.55)
        message = str(excinfo.value)
        assert "p_move_nni=0.55" in message
        assert "p_move_slide=0.6" in message

    def test_a_mix_stated_in_full_is_taken_as_stated(self):
        """No normalizing: a caller who states four numbers gets those four."""
        p = ArchiveParams(p_move_spr=0.20, p_move_nni=0.55, p_move_slide=0.20,
                          p_move_scale=0.05)
        assert (p.p_move_spr, p.p_move_nni) == (0.20, 0.55)
        assert (p.p_move_slide, p.p_move_scale) == (0.20, 0.05)

    def test_a_frequency_finer_than_a_thousandth_is_refused(self):
        """The cap is what makes the sum check exact, so it is enforced.

        A mix computed by normalizing weights lands here, and the message says
        what to state instead.
        """
        with pytest.raises(ValueError, match="decimal places"):
            ArchiveParams(p_move_spr=0.5216948895383938, p_move_nni=0.3536,
                          p_move_slide=0.0223, p_move_scale=0.1024)

    def test_the_precision_refusal_names_the_value_to_state(self):
        with pytest.raises(ValueError) as excinfo:
            ArchiveParams(p_move_spr=0.5216948895383938, p_move_nni=0.3536,
                          p_move_slide=0.0223, p_move_scale=0.1024)
        assert "0.522" in str(excinfo.value)

    def test_every_three_decimal_value_is_accepted(self):
        """The cap admits the whole grid it claims to, with nothing at its edge lost."""
        for i in range(0, 1001, 7):
            spr = i / 1000
            rest = round(1.0 - spr, 3)
            ArchiveParams(p_move_spr=spr, p_move_nni=rest,
                          p_move_slide=0.0, p_move_scale=0.0)

    def test_the_sum_is_checked_in_whole_thousandths(self):
        """A mix off by a thousandth is refused, so the check is not slack.

        The cap on precision buys an exact test. Nothing between these and a
        valid mix is representable, so there is no tolerance to tune.
        """
        with pytest.raises(ValueError, match="sum to 1"):
            ArchiveParams(p_move_spr=0.101, p_move_nni=0.25, p_move_slide=0.60,
                          p_move_scale=0.05)
        with pytest.raises(ValueError, match="sum to 1"):
            ArchiveParams(p_move_spr=0.099, p_move_nni=0.25, p_move_slide=0.60,
                          p_move_scale=0.05)

    def test_the_thresholds_are_the_running_total(self):
        p = ArchiveParams(p_move_spr=0.20, p_move_nni=0.55, p_move_slide=0.20,
                          p_move_scale=0.05)
        assert p.move_thresholds == pytest.approx((0.20, 0.75, 0.95))

    def test_the_last_threshold_leaves_the_scale_the_remainder(self):
        """The fourth bound is 1, so a draw at or above the third is a scale."""
        p = ArchiveParams()
        assert 1.0 - p.move_thresholds[-1] == pytest.approx(p.p_move_scale)

    def test_a_single_move_mix_gives_degenerate_thresholds(self):
        """All of one move is legal, and the bounds say which move it is."""
        p = ArchiveParams(p_move_spr=0.0, p_move_nni=1.0, p_move_slide=0.0,
                          p_move_scale=0.0)
        assert p.move_thresholds == pytest.approx((0.0, 1.0, 1.0))


class TestOverridesReachTheClassThatDeclaresThem:
    """One front door for parameters that two classes divide between them.

    A caller states parameters without knowing which class holds which, so an
    entry point does not have to redeclare them and cannot carry a second copy
    of a default that disagrees with the first.
    """

    def test_a_survey_parameter_goes_to_the_survey(self):
        from hifuku.params import split_overrides
        survey, device = split_overrides({"cell": 0.1, "n_iters": 5})
        assert survey == {"cell": 0.1, "n_iters": 5}
        assert device == {}

    def test_a_device_parameter_goes_to_the_device(self):
        from hifuku.params import split_overrides
        survey, device = split_overrides({"extent": 2.0})
        assert survey == {}
        assert device == {"extent": 2.0}

    def test_a_mixed_statement_is_split(self):
        from hifuku.params import split_overrides
        survey, device = split_overrides({"cell": 0.1, "extent": 2.0})
        assert survey == {"cell": 0.1} and device == {"extent": 2.0}

    def test_nothing_stated_splits_into_nothing(self):
        from hifuku.params import split_overrides
        assert split_overrides({}) == ({}, {})

    def test_every_field_of_both_classes_is_routed(self):
        """No parameter is left without a home, now or as fields are added."""
        from hifuku.params import split_overrides
        for cls in (ArchiveParams, GpuParams):
            for f in dataclasses.fields(cls):
                survey, device = split_overrides({f.name: f.default})
                assert len(survey) + len(device) == 1

    def test_an_unknown_name_is_refused(self):
        from hifuku.params import split_overrides
        with pytest.raises(ValueError, match="not a survey parameter"):
            split_overrides({"zzzzzzzzzz": 1})

    def test_an_unknown_name_lists_what_is_accepted(self):
        from hifuku.params import split_overrides
        with pytest.raises(ValueError) as excinfo:
            split_overrides({"zzzzzzzzzz": 1})
        assert "cell" in str(excinfo.value)

    @pytest.mark.parametrize("typo,meant", [
        ("p_move_nnni", "p_move_nni"),
        ("cel", "cell"),
        ("n_iter", "n_iters"),
        ("extnt", "extent"),
    ])
    def test_a_near_miss_names_the_parameter_meant(self, typo, meant):
        """A doubled or dropped letter is a typo, so say the name, not the list."""
        from hifuku.params import split_overrides
        with pytest.raises(ValueError) as excinfo:
            split_overrides({typo: 1})
        assert f"Did you mean {meant!r}?" in str(excinfo.value)


class TestTheHaltRule:
    """A survey runs one of two halt rules, and its parameters follow the rule."""

    def test_the_default_halt_rule_is_the_qd_score(self):
        p = ArchiveParams()
        assert p.halt_rule == "qd_score" and p.qd_tau == constants.HALT_QD_TAU

    def test_an_unknown_halt_rule_is_refused(self):
        with pytest.raises(ValueError, match="halt_rule"):
            ArchiveParams(halt_rule="sometimes")

    def test_a_changed_rate_parameter_under_the_qd_rule_is_refused(self):
        with pytest.raises(ValueError, match="rate rule"):
            ArchiveParams(rate_window=constants.HALT_RATE_WINDOW + 1)

    def test_a_changed_qd_parameter_under_the_rate_rule_is_refused(self):
        with pytest.raises(ValueError, match="QD-score rule"):
            ArchiveParams(halt_rule="rate", qd_tau=0.1)

    def test_parameters_of_the_other_rule_at_their_defaults_are_accepted(self):
        # A batch file may name every parameter; defaults never raise.
        ArchiveParams(halt_rule="rate", qd_tau=constants.HALT_QD_TAU)
        ArchiveParams(rate_window=constants.HALT_RATE_WINDOW)

    def test_qd_tau_must_lie_between_zero_and_one(self):
        for bad in (0.0, 1.0, -0.1):
            with pytest.raises(ValueError, match="qd_tau"):
                ArchiveParams(qd_tau=bad)

    def test_the_halt_rule_is_a_command_line_flag(self):
        import argparse

        from hifuku.cli import _add_parameter_flags
        parser = argparse.ArgumentParser()
        _add_parameter_flags(parser)
        args = parser.parse_args(["--halt-rule", "rate"])
        assert args.halt_rule == "rate"


class TestDigestedFieldsFollowTheSchema:
    """Each record schema hashes a frozen set of parameter names."""

    def test_the_current_digested_set_is_the_schema_13_set(self):
        from hifuku.params import DIGESTED_FIELDS_V13, digested_fields
        assert tuple(digested_fields(ArchiveParams)) == DIGESTED_FIELDS_V13

    def test_the_schema_12_set_is_frozen(self):
        from hifuku.params import DIGESTED_FIELDS_V12
        assert DIGESTED_FIELDS_V12 == (
            "cell", "converge", "coverage_eps", "force_full_run",
            "gate_window", "logl_floor", "logl_margin", "logl_margin_coeff",
            "n_iters", "origin", "p_move_nni", "p_move_scale", "p_move_slide",
            "p_move_spr", "precision_eps", "scale_width", "seed",
            "sigma_slide")

    def test_an_old_record_rebuilds_under_the_rate_rule_with_its_thresholds(
            self):
        old = dict(ArchiveParams(halt_rule="rate").__dict__)
        for new, legacy in (("rate_coverage_eps", "coverage_eps"),
                            ("rate_precision_eps", "precision_eps"),
                            ("rate_window", "gate_window")):
            old[legacy] = old.pop(new)
        del old["halt_rule"], old["qd_tau"]
        old["gate_window"] = 7
        p = ArchiveParams.from_record(old, schema=12)
        assert p.halt_rule == "rate" and p.rate_window == 7

    def test_a_new_record_rebuilds_as_stored(self):
        stored = dict(ArchiveParams(qd_tau=0.2).__dict__)
        assert ArchiveParams.from_record(stored, schema=13).qd_tau == 0.2

    def test_a_qd_record_of_schema_14_halts_on_one_reading(self):
        """Records of schema 13 and 14 halted on a single reading."""
        stored = dict(ArchiveParams().__dict__)
        del stored["legacy_qd_halt"]
        for schema in (13, 14):
            assert ArchiveParams.from_record(stored, schema).legacy_qd_halt
        assert not ArchiveParams.from_record(stored, 15).legacy_qd_halt

    def test_a_rate_record_needs_no_qd_flag(self):
        stored = dict(ArchiveParams(halt_rule="rate").__dict__)
        assert not ArchiveParams.from_record(stored, 14).legacy_qd_halt

    def test_the_qd_flag_is_not_digested(self):
        from hifuku.params import DIGESTED_FIELDS_V13, digested_fields
        assert "legacy_qd_halt" not in DIGESTED_FIELDS_V13
        assert "legacy_qd_halt" not in digested_fields(ArchiveParams)
