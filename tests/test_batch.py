"""A batch: which genes to survey on which charts, inside which framework.

The batch is the half of the old plan file that is not a coordinate system.
These tests fix where the seam falls: a batch names genes and run parameters, a
framework names anchors and settings, and a batch means nothing until it is
paired with one.
"""
import pytest

from hifuku.batch import Batch, WorkSpec
from hifuku.framework import Framework, FrameworkSpec


def _batch(spec, **overrides):
    kwargs = dict(framework=spec, label="x",
                  work=[WorkSpec(chart=0, genes=["gA"])],
                  params={"n_iters": 100}, gpu_params={})
    kwargs.update(overrides)
    return Batch(**kwargs)


def test_a_batch_reads_a_framework_by_reference(tmp_path, synthetic_spec):
    """Several batches share one framework file, so the frame is written once."""
    fpath = tmp_path / "framework.toml"
    synthetic_spec.to_toml(fpath)
    bpath = tmp_path / "batch.toml"
    bpath.write_text(
        f'framework = "{fpath.name}"\nlabel = "pass1"\n\n'
        '[[work]]\nchart = 0\ngenes = ["gA"]\n\n[params]\nn_iters = 100\n')
    batch = Batch.from_toml(bpath)
    assert batch.label == "pass1"
    assert batch.resolve_framework().charts == synthetic_spec.charts


def test_a_batch_carries_an_inline_framework(tmp_path, synthetic_spec):
    """One batch standing alone needs no second file."""
    path = tmp_path / "batch.toml"
    _batch(synthetic_spec, label="solo").to_toml(path)
    back = Batch.from_toml(path)
    assert back.label == "solo"
    assert back.resolve_framework() == synthetic_spec
    assert back.work == [WorkSpec(chart=0, genes=["gA"])]
    assert back.params == {"n_iters": 100}


def test_work_naming_a_chart_that_does_not_exist_raises(synthetic_spec):
    with pytest.raises(ValueError, match="chart 3"):
        _batch(synthetic_spec, work=[WorkSpec(chart=3, genes=["gA"])]).validate()


def test_work_naming_a_gene_the_framework_lacks_raises(synthetic_spec):
    with pytest.raises(ValueError, match="gZ"):
        _batch(synthetic_spec,
               work=[WorkSpec(chart=0, genes=["gZ"])]).validate()


def test_a_batch_names_its_genes_and_the_framework_names_its_anchors(
        synthetic_spec):
    """The seam this plan cuts, asserted directly.

    A gene need not anchor the chart it is surveyed on, which is why the two
    lists were never the same list.
    """
    batch = _batch(synthetic_spec, work=[WorkSpec(chart=0, genes=["gB"])])
    batch.validate()
    assert synthetic_spec.charts[0] == ("gA", "gB", "gC")


def test_a_plan_file_is_refused_and_the_format_is_named(tmp_path):
    """A charts stanza carrying genes is the shape of a file from before the
    framework and the batch were separated. Say so."""
    path = tmp_path / "plan.toml"
    path.write_text(
        'model = "lg"\nw = 0.5\n\n[alignments]\n'
        'gA = "a.faa"\ngB = "b.faa"\ngC = "c.faa"\n\n'
        '[[charts]]\nanchors = ["gA", "gB", "gC"]\ngenes = ["gA", "gB"]\n')
    with pytest.raises(ValueError, match="plan file"):
        Batch.from_toml(path)


def test_a_task_is_one_gene_on_one_chart(synthetic_spec):
    fw = Framework.build(synthetic_spec)
    batch = _batch(synthetic_spec,
                   work=[WorkSpec(chart=0, genes=["gA", "gB"])])
    tasks = batch.tasks(fw)
    assert [(t.chart, t.gene) for t in tasks] == [(0, "gA"), (0, "gB")]
    assert len({t.digest for t in tasks}) == 2


def test_the_tuning_does_not_change_what_a_batch_asks(synthetic_spec):
    """A host run and a device run of one batch ask the same questions.

    The backends resolve these three parameters to different values, so a task
    digest that covered them would give one batch two identities depending on
    where it ran, and "same task, different result" could never be seen.
    """
    fw = Framework.build(synthetic_spec)
    host = _batch(synthetic_spec, params={
        "n_iters": 100, "n_walkers": 1, "walk_steps": 1,
        "checkpoint_every": 500})
    device = _batch(synthetic_spec, params={
        "n_iters": 100, "n_walkers": 512, "walk_steps": 8,
        "checkpoint_every": 4096})
    assert [t.digest for t in host.tasks(fw)] == \
        [t.digest for t in device.tasks(fw)]


def test_the_niche_size_does_change_what_a_batch_asks(synthetic_spec):
    """A sketch and a deep survey share a framework and ask different things."""
    fw = Framework.build(synthetic_spec)
    sketch = _batch(synthetic_spec, params={"n_iters": 100, "cell": 0.05})
    deep = _batch(synthetic_spec, params={"n_iters": 100, "cell": 0.01})
    assert [t.digest for t in sketch.tasks(fw)] != \
        [t.digest for t in deep.tasks(fw)]


def test_a_task_means_nothing_outside_its_framework(synthetic_spec):
    """The framework digest is the first part of every task digest."""
    fw = Framework.build(synthetic_spec)
    other = Framework.build(
        FrameworkSpec(**{**synthetic_spec.__dict__, "w": 0.25}))
    batch = _batch(synthetic_spec)
    assert [t.digest for t in batch.tasks(fw)] != \
        [t.digest for t in batch.tasks(other)]


def test_an_unknown_parameter_raises_where_it_was_written(synthetic_spec):
    with pytest.raises(ValueError, match="n_iterations"):
        _batch(synthetic_spec, params={"n_iterations": 100})
