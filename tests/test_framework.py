"""The framework: the charts, and everything needed to build them.

A framework is what two surveys must share before their coordinates can be
compared. These tests fix the two properties that makes possible: the recipe
survives a round trip through a text file, and building it twice from one recipe
gives one digest.
"""
from pathlib import Path

import h5py
import pytest

from hifuku.framework import Framework, FrameworkSpec, explain_mismatch


def test_the_spec_round_trips_through_toml(tmp_path):
    spec = FrameworkSpec(
        alignments={"gA": "a.faa", "gB": "b.faa", "gC": "c.faa"},
        charts=[("gA", "gB", "gC")],
        model="lg", w=0.5, min_occupancy=0.0, metric="branch_score")
    path = tmp_path / "framework.toml"
    spec.to_toml(path)
    back = FrameworkSpec.from_toml(path)
    assert back == spec


def test_a_chart_naming_an_unknown_alignment_raises():
    """The typo is reported where it was written."""
    with pytest.raises(ValueError, match="gZ"):
        FrameworkSpec(alignments={"gA": "a.faa"},
                      charts=[("gA", "gA", "gZ")],
                      model="lg", w=0.5, min_occupancy=0.0)


def test_a_label_that_cannot_name_a_group_raises():
    """An alignment label names an HDF5 group, so a slash in one would make a
    subgroup rather than a gene."""
    with pytest.raises(ValueError, match="ar/PF00410"):
        FrameworkSpec(alignments={"ar/PF00410": "a.faa"}, charts=[],
                      model="lg", w=0.5, min_occupancy=0.0)


def test_building_twice_from_one_spec_gives_one_digest(synthetic_spec):
    """A framework is a function of its inputs, or it cannot be a key."""
    first = Framework.build(synthetic_spec)
    second = Framework.build(synthetic_spec)
    assert first.digest() == second.digest()


def test_a_different_metric_weight_is_a_different_framework(synthetic_spec):
    other = FrameworkSpec(**{**synthetic_spec.__dict__, "w": 0.25})
    assert Framework.build(synthetic_spec).digest() != \
        Framework.build(other).digest()


def test_building_records_what_each_step_cost(synthetic_spec):
    """Neighbor joining is the expensive step and it is paid once.

    A framework is built once and surveyed by many batches, so its cost belongs
    to it rather than to whichever run happened to be first. Reading the
    alignments, building the trees, digesting the files and embedding the
    charts scale differently, so each is recorded apart from the others.
    """
    fw = Framework.build(synthetic_spec)
    for step in ("prepare/alignments", "prepare/trees", "prepare/digests",
                 "prepare/charts"):
        assert f"{step}/wall" in fw.timing, step
    assert fw.wall_seconds > 0.0
    assert fw.wall_seconds == pytest.approx(
        sum(fw.timing[f"{s}/wall"] for s in
            ("prepare/alignments", "prepare/trees", "prepare/digests",
             "prepare/charts")))
    assert "prepare/trees" in fw.timing_report()


def test_the_build_cost_is_not_part_of_the_digest(synthetic_spec):
    """Two frameworks that define the same coordinates are the same framework,
    however long each one took to build."""
    fw = Framework.build(synthetic_spec)
    before = fw.digest()
    fw.timing = dict(fw.timing, **{"prepare/trees/wall": 999.0})
    assert fw.digest() == before


def test_the_build_cost_survives_the_round_trip(tmp_path, synthetic_spec):
    fw = Framework.build(synthetic_spec)
    path = tmp_path / "f.h5"
    with h5py.File(path, "w") as f:
        fw.write(f.create_group("framework"))
    with h5py.File(path, "r") as f:
        back = Framework.read(f["framework"])
    assert back.timing == fw.timing
    assert back.wall_seconds == pytest.approx(fw.wall_seconds)


def test_a_framework_recording_no_timing_reads_as_zero(tmp_path,
                                                       synthetic_spec):
    """A reader gets zero rather than an error."""
    fw = Framework.build(synthetic_spec)
    path = tmp_path / "f.h5"
    with h5py.File(path, "w") as f:
        fw.write(f.create_group("framework"))
    with h5py.File(path, "a") as f:
        for key in [k for k in f["framework"].attrs if k.startswith("timing/")]:
            del f["framework"].attrs[key]
    with h5py.File(path, "r") as f:
        back = Framework.read(f["framework"])
    assert back.timing == {}
    assert back.wall_seconds == 0.0
    assert "carries no timing" in back.timing_report()


def test_the_framework_round_trips_through_hdf5(tmp_path, synthetic_spec):
    """The digest survives the file, or the file cannot carry the claim."""
    fw = Framework.build(synthetic_spec)
    path = tmp_path / "f.h5"
    with h5py.File(path, "w") as f:
        fw.write(f.create_group("framework"))
    with h5py.File(path, "r") as f:
        back = Framework.read(f["framework"])
    assert back.digest() == fw.digest()
    assert [a.label for a in back.alignments] == [a.label for a in fw.alignments]
    assert back.charts[0].anchors == fw.charts[0].anchors
    assert back.min_occupancy == fw.min_occupancy
    assert back.provenance == fw.provenance


def test_the_namespace_order_survives_the_file(tmp_path):
    """A framework read back numbers its taxa as the one that wrote it did.

    A taxon's position in the namespace is its global index, the index fixes the
    leaf order every tree is numbered in, and a walk picks a node by drawing an
    index.  A round trip that renumbered them would give the same framework two
    numberings and send an otherwise identical survey to two places.

    This builds a framework whose taxa arrive in the reverse of sorted order, so
    a round trip that sorted them would be caught.
    """
    names = ["zeta", "yank", "xray", "whim"]
    rows = {
        "gA": ["EEEEFFFFPP", "EEEEFFFFPW", "EEEEFFFFWW", "EEEEFFWWWW"],
        "gB": ["EEFFFFPPPP", "EEFFFFPPWW", "EEFFFFWWWW", "EEFFWWWWWW"],
        "gC": ["EFFFFPPPPP", "EFFFFPPWWW", "EFFFFWWWWW", "EFFWWWWWWW"],
    }
    paths = {}
    for label, seqs in rows.items():
        p = tmp_path / f"{label}.faa"
        p.write_text("".join(f">{names[i]}\n{s}\n"
                             for i, s in enumerate(seqs)))
        paths[label] = str(p)
    fw = Framework.build(FrameworkSpec(
        alignments=paths, charts=[("gA", "gB", "gC")], model="lg", w=0.5,
        min_occupancy=0.0, metric="branch_score"))
    assert fw.taxon_table.labels != sorted(fw.taxon_table.labels)

    path = tmp_path / "f.h5"
    with h5py.File(path, "w") as f:
        fw.write(f.create_group("framework"))
    with h5py.File(path, "r") as f:
        back = Framework.read(f["framework"])
    assert back.taxon_table.labels == fw.taxon_table.labels
    assert back.digest() == fw.digest()


def test_an_alignment_is_reached_by_its_label(tmp_path, synthetic_spec):
    """A reader types the gene, not an index into a list."""
    fw = Framework.build(synthetic_spec)
    path = tmp_path / "f.h5"
    with h5py.File(path, "w") as f:
        fw.write(f.create_group("framework"))
    with h5py.File(path, "r") as f:
        assert "framework/alignments/gA" in f


def test_the_distance_correction_survives_the_round_trip(tmp_path,
                                                         synthetic_spec):
    """A capped pair is neither a distance nor an estimate of one, so the count
    travels with the tree it damaged."""
    fw = Framework.build(synthetic_spec)
    path = tmp_path / "f.h5"
    with h5py.File(path, "w") as f:
        fw.write(f.create_group("framework"))
    with h5py.File(path, "r") as f:
        back = Framework.read(f["framework"])
    before = fw.alignment("gA").correction
    after = back.alignment("gA").correction
    assert after.n_saturated == before.n_saturated
    assert after.n_taxa == before.n_taxa
    assert after.cap == before.cap


def test_a_framework_edited_by_hand_is_refused(tmp_path, synthetic_spec):
    """The stored digest is checked against what was read.

    A file truncated in transit, or edited to move a chart, would otherwise be
    read as a framework that runs could be checked against.
    """
    fw = Framework.build(synthetic_spec)
    path = tmp_path / "f.h5"
    with h5py.File(path, "w") as f:
        fw.write(f.create_group("framework"))
    with h5py.File(path, "a") as f:
        f["framework/charts/0/P"][1, 0] += 0.5
    with h5py.File(path, "r") as f:
        with pytest.raises(ValueError, match="digest"):
            Framework.read(f["framework"])


def test_a_spec_asking_for_these_coordinates_passes(synthetic_spec):
    """Appending reuses a built framework, so the batch is checked against it.

    The check reads the inputs a framework is built from rather than building
    one, which is what makes appending cheap.
    """
    Framework.build(synthetic_spec).check_spec(synthetic_spec)


@pytest.mark.parametrize("field,value", [
    ("w", 0.25),
    ("min_occupancy", 0.5),
    ("model", "wag"),
])
def test_a_spec_asking_for_other_coordinates_is_refused(synthetic_spec, field,
                                                        value):
    framework = Framework.build(synthetic_spec)
    other = FrameworkSpec(**{**synthetic_spec.__dict__, field: value})
    with pytest.raises(ValueError):
        framework.check_spec(other)


def test_a_spec_whose_charts_are_reordered_is_refused(tmp_path,
                                                      synthetic_spec):
    """A chart is referred to by position, so the order has to agree."""
    spec = FrameworkSpec(**{**synthetic_spec.__dict__,
                            "charts": [("gA", "gB", "gC"), ("gC", "gB", "gA")],
                            "chart_labels": []})
    framework = Framework.build(spec)
    swapped = FrameworkSpec(**{**spec.__dict__,
                               "charts": [("gC", "gB", "gA"),
                                          ("gA", "gB", "gC")],
                               "chart_labels": []})
    with pytest.raises(ValueError, match="referred to by position"):
        framework.check_spec(swapped)


def test_a_spec_whose_alignment_changed_is_refused(tmp_path, synthetic_spec):
    framework = Framework.build(synthetic_spec)
    path = Path(synthetic_spec.alignments["gA"])
    path.write_text(path.read_text().replace("EEEEFFFFPP", "EEEEFFFFPY"))
    with pytest.raises(ValueError, match="not the one this framework"):
        framework.check_spec(synthetic_spec)


def test_a_mismatch_names_what_differs(synthetic_spec):
    """A hex mismatch is not a diagnosis. The likely cause is named."""
    a = Framework.build(synthetic_spec)
    b = Framework.build(synthetic_spec)
    b.provenance = dict(b.provenance, hifuku_version="9.9.9")
    report = explain_mismatch(a, b)
    assert "hifuku_version" in report
    assert "9.9.9" in report


def test_a_mismatch_in_one_environment_says_the_inputs_differ(synthetic_spec):
    """Two frameworks built here disagree only if what went in disagreed."""
    a = Framework.build(synthetic_spec)
    b = Framework.build(FrameworkSpec(**{**synthetic_spec.__dict__, "w": 0.25}))
    report = explain_mismatch(a, b)
    assert "same environment" in report


# ---- recording which search chose the anchors ------------------------------

def test_to_toml_appends_the_lines_it_is_given(synthetic_spec, tmp_path):
    """The search table is written through the same routine as the framework.

    One routine writes the framework file, so a file with a search table and a
    file without one are written the same way.
    """
    spec = synthetic_spec
    plain = tmp_path / "plain.toml"
    spec.to_toml(plain)
    with_extra = tmp_path / "with_extra.toml"
    spec.to_toml(with_extra, extra_lines=["", "[search]", "seed = 7"])

    assert with_extra.read_text() == plain.read_text().rstrip("\n") + \
        "\n\n[search]\nseed = 7\n"


def _searched(**over):
    """A SearchResult standing for one the search would return."""
    import numpy as np

    from hifuku.framework_search import SearchResult

    fields = dict(
        pool=np.array([0, 1, 2]), chosen=np.array([0]),
        anchors=[("gA", "gB", "gC")], genes=[["gA", "gB", "gC", "gD"]],
        score=0.3882, seed=7, draws=59, quantile=0.05, confidence=0.95,
        discarded=3, exhaustive=False, heuristic_score=0.41,
        heuristic_won=False, loose_frame=True,
        scored=[((0, 1, 2), 0.3882)])
    return SearchResult(**{**fields, **over})


def _spec_with(result, tmp_path):
    """Write a framework file carrying ``result``, and read it back."""
    import tomllib

    from hifuku.framework import search_toml_lines

    spec = FrameworkSpec(
        alignments={"gA": "a.faa", "gB": "b.faa", "gC": "c.faa",
                    "gD": "d.faa"},
        charts=[("gA", "gB", "gC")], model="lg", w=0.5, min_occupancy=0.0,
        metric="branch_score")
    path = tmp_path / "f.toml"
    path.write_text("\n".join(spec.as_toml_lines()
                              + search_toml_lines(result)) + "\n")
    return spec, tomllib.loads(path.read_text())


def test_a_framework_file_keeps_the_search_that_chose_it(tmp_path):
    """The seed has to survive, because a run is reproduced from it."""
    result = _searched()
    spec, raw = _spec_with(result, tmp_path)
    assert raw["search"]["seed"] == result.seed
    assert raw["search"]["draws"] == result.draws
    assert raw["search"]["confidence"] == pytest.approx(result.confidence)
    assert raw["search"]["quantile"] == pytest.approx(result.quantile)
    assert raw["search"]["score"] == pytest.approx(result.score)
    assert raw["search"]["discarded"] == result.discarded
    assert raw["search"]["loose_frame"] == result.loose_frame
    assert raw["search"]["heuristic_won"] == result.heuristic_won


def test_the_reader_ignores_the_search_it_does_not_model(tmp_path):
    """A framework is a coordinate system; how it was picked is about it."""
    spec, raw = _spec_with(_searched(), tmp_path)
    assert FrameworkSpec.from_mapping(raw).charts == spec.charts
    assert FrameworkSpec.from_mapping(raw).alignments == spec.alignments


def test_an_exhaustive_search_claims_no_confidence(tmp_path):
    """Every pool was scored, so there is no sample to be confident about."""
    _spec, raw = _spec_with(_searched(exhaustive=True, draws=20), tmp_path)
    assert raw["search"]["exhaustive"] is True
    assert "confidence" not in raw["search"]
    assert "quantile" not in raw["search"]


def test_a_heuristic_score_that_is_not_a_number_is_left_out(tmp_path):
    """The spreading pool is not always usable, and then it has no score."""
    _spec, raw = _spec_with(_searched(heuristic_score=float("inf")), tmp_path)
    assert "heuristic_score" not in raw["search"]
