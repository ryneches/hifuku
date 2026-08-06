from pathlib import Path
import pytest
from hifuku.cli import main

_SYNTH = Path(__file__).resolve().parents[1] / "datasets" / "synthetic_2d"
_present = pytest.mark.skipif(
    not (_SYNTH / "geneA.fasta").exists(), reason="synthetic dataset absent")


@_present
def test_survey_writes_loadable_file(tmp_path):
    out = tmp_path / "survey.h5"
    main(["survey",
          str(_SYNTH / "geneA.fasta"), str(_SYNTH / "geneB.fasta"),
          str(_SYNTH / "geneC.fasta"), str(out),
          "--device", "cpu", "--model", "jc69", "--seed", "0",
          "--n-iters", "3000", "--description", "smoke", "--author", "t"])
    assert out.exists()
    from hifuku.survey_io import load_survey
    s = load_survey(out)
    assert len(s.genes) == 3 and len(s.charts) == 1
    assert s.description == "smoke"
    assert all(c.archive(g.label).n_filled > 0 for c in s.charts for g in s.genes)


def test_survey_requires_three_alignments(tmp_path, capsys):
    with pytest.raises(SystemExit):
        main(["survey", "a.fa", "b.fa", str(tmp_path / "o.h5"),
              "--device", "cpu"])


def test_inspect_prints_summary(tmp_path, capsys):
    from tests.test_survey_io import _tiny_survey
    from hifuku.survey_io import save_survey
    tt, tri, r, results = _tiny_survey(tmp_path)
    out = tmp_path / "s.h5"
    save_survey(out, taxon_table=tt, triangle=tri, gene_labels=["gA", "gB", "gC"],
                alignment_paths=[None, None, None], results=results,
                model_label="jc69", device="cpu", seed=0, n_iters=100,
                description="hello", author="ada")
    main(["inspect", str(out)])
    text = capsys.readouterr().out
    assert "hello" in text and "gA" in text and "author" in text.lower()
    assert "n_filled" in text or "filled" in text.lower()
    assert "4 taxa" in text
