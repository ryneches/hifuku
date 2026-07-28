"""
Tests for the 'hifuku surface' and 'hifuku inspect' CLI subcommands
(Steps C2 and C3).

Uses the same four-taxon FASTA fixtures as test_save_surface.py.
All runs use minimal params (1 chain, 2 rounds, 3 steps, 4 probe steps,
8 particles) to keep wall-clock time under a second.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import io
import json

from hifuku.cli import _build_parser, _resolve_labels
from hifuku.surface import load_surface


# ---------------------------------------------------------------------------
# FASTA fixtures
#
# Four-taxon, 80-site sequences designed to produce NJ trees with B_frac > 0.35.
#
# The B_frac = 2B/(A+C) condition requires the internal branch (e) to satisfy
# e/leaf_branch <= 2.73.  With 20-site sequences the internal branch dominates
# (ratio ~5.6) and B_frac falls to ~0.007.  The construction here uses 10 sites
# of topology signal and 10 sites of per-taxon private variation so the ratio is
# ~1.2 and B_frac ~ 0.73.
#
# Layout (80 sites):
#   0-9   : topology-informative signal (clade pair has 'A', other pair has 'G')
#   10-19 : A-private  (A='G', B,C,D='A')
#   20-29 : B-private  (B='G', A,C,D='A')
#   30-39 : C-private  (C='G', A,B,D='A')
#   40-49 : D-private  (D='G', A,B,C='A')
#   50-79 : invariant  (all 'A')
#
# Gene 1 topology ((A,B),(C,D)): signal sites have A,B='A' and C,D='G'.
# Gene 2 topology ((A,C),(B,D)): signal sites have A,C='A' and B,D='G'.
# Gene 3 topology ((A,D),(B,C)): signal sites have A,D='A' and B,C='G'.

def _fasta(taxa_seqs: dict) -> str:
    return "".join(f">{t}\n{s}\n" for t, s in taxa_seqs.items())

# Gene 1: ((A,B),(C,D))
_GENE1 = _fasta({
    "A": "A"*10 + "G"*10 + "A"*60,
    "B": "A"*20 + "G"*10 + "A"*50,
    "C": "G"*10 + "A"*20 + "G"*10 + "A"*40,
    "D": "G"*10 + "A"*30 + "G"*10 + "A"*30,
})
# Gene 2: ((A,C),(B,D))
_GENE2 = _fasta({
    "A": "A"*10 + "G"*10 + "A"*60,
    "B": "G"*10 + "A"*10 + "G"*10 + "A"*50,
    "C": "A"*30 + "G"*10 + "A"*40,
    "D": "G"*10 + "A"*30 + "G"*10 + "A"*30,
})
# Gene 3: ((A,D),(B,C))
_GENE3 = _fasta({
    "A": "A"*10 + "G"*10 + "A"*60,
    "B": "G"*10 + "A"*10 + "G"*10 + "A"*50,
    "C": "G"*10 + "A"*20 + "G"*10 + "A"*40,
    "D": "A"*40 + "G"*10 + "A"*30,
})


@pytest.fixture(scope="module")
def fasta_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("cli_surface")
    (d / "geneA.fasta").write_text(_GENE1)
    (d / "geneB.fasta").write_text(_GENE2)
    (d / "geneC.fasta").write_text(_GENE3)
    return d


def _run_surface_cmd(fasta_dir, output, extra_args=None):
    """Invoke _cmd_surface via the argument parser with minimal params."""
    parser = _build_parser()
    fa = str(fasta_dir / "geneA.fasta")
    fb = str(fasta_dir / "geneB.fasta")
    fc = str(fasta_dir / "geneC.fasta")
    argv = [
        "surface", fa, fb, fc, str(output),
        "--n-chains", "1",
        "--n-rounds", "2",
        "--steps-per-round", "3",
        "--n-probe", "4",
        "--n-max", "8",
        "--delta-t", "30.0",
    ]
    if extra_args:
        argv.extend(extra_args)
    args = parser.parse_args(argv)
    args.func(args)


# ---------------------------------------------------------------------------
# _resolve_labels unit tests

class TestResolveLabels:
    def test_stem_default(self, fasta_dir):
        paths = [
            str(fasta_dir / "geneA.fasta"),
            str(fasta_dir / "geneB.fasta"),
            str(fasta_dir / "geneC.fasta"),
        ]
        assert _resolve_labels(paths, None) == ["geneA", "geneB", "geneC"]

    def test_stem_collision_exits(self, fasta_dir, tmp_path):
        dup = tmp_path / "dup"
        dup.mkdir()
        (dup / "geneA.fasta").write_text(_GENE1)
        (dup / "geneA_2.fasta").write_text(_GENE2)
        # Create another file named geneA to force a collision
        paths = [
            str(fasta_dir / "geneA.fasta"),
            str(fasta_dir / "geneA.fasta"),  # duplicate stem
            str(fasta_dir / "geneC.fasta"),
        ]
        with pytest.raises(SystemExit) as exc:
            _resolve_labels(paths, None)
        assert exc.value.code == 1

    def test_relabel_empty_string_gives_gene_N(self, fasta_dir):
        paths = [str(fasta_dir / "geneA.fasta")] * 3
        assert _resolve_labels(paths, "") == ["gene_0", "gene_1", "gene_2"]

    def test_relabel_explicit(self, fasta_dir):
        paths = [str(fasta_dir / "geneA.fasta")] * 3
        assert _resolve_labels(paths, "x, y, z") == ["x", "y", "z"]

    def test_relabel_wrong_length_exits(self, fasta_dir):
        paths = [str(fasta_dir / "geneA.fasta")] * 3
        with pytest.raises(SystemExit) as exc:
            _resolve_labels(paths, "a,b")
        assert exc.value.code == 1


# ---------------------------------------------------------------------------
# Full end-to-end CLI tests

class TestSurfaceCLI:
    def test_basic_run_exits_zero(self, fasta_dir, tmp_path):
        out = tmp_path / "out.h5"
        _run_surface_cmd(fasta_dir, out)
        assert out.exists()

    def test_output_is_loadable_v7(self, fasta_dir, tmp_path):
        out = tmp_path / "out.h5"
        _run_surface_cmd(fasta_dir, out)
        surfs, meta = load_surface(out)
        assert len(surfs) == 3

    def test_schema_version_is_8(self, fasta_dir, tmp_path):
        import h5py
        out = tmp_path / "out.h5"
        _run_surface_cmd(fasta_dir, out)
        with h5py.File(out, "r") as f:
            assert int(f.attrs["schema_version"]) == 8

    def test_default_stems_as_labels(self, fasta_dir, tmp_path):
        out = tmp_path / "out.h5"
        _run_surface_cmd(fasta_dir, out)
        _, meta = load_surface(out)
        assert meta["gene_labels"] == ["geneA", "geneB", "geneC"]

    def test_relabel_explicit(self, fasta_dir, tmp_path):
        out = tmp_path / "out.h5"
        _run_surface_cmd(fasta_dir, out, ["--relabel", "x,y,z"])
        _, meta = load_surface(out)
        assert meta["gene_labels"] == ["x", "y", "z"]

    def test_relabel_auto_gene_n(self, fasta_dir, tmp_path):
        out = tmp_path / "out.h5"
        _run_surface_cmd(fasta_dir, out, ["--relabel"])
        _, meta = load_surface(out)
        assert meta["gene_labels"] == ["gene_0", "gene_1", "gene_2"]

    def test_relabel_wrong_length_exits(self, fasta_dir, tmp_path):
        parser = _build_parser()
        fa = str(fasta_dir / "geneA.fasta")
        fb = str(fasta_dir / "geneB.fasta")
        fc = str(fasta_dir / "geneC.fasta")
        args = parser.parse_args([
            "surface", fa, fb, fc, str(tmp_path / "out.h5"),
            "--relabel", "a,b",
            "--n-chains", "1", "--n-rounds", "2", "--steps-per-round", "3",
            "--n-probe", "4", "--n-max", "8",
        ])
        with pytest.raises(SystemExit) as exc:
            args.func(args)
        assert exc.value.code == 1

    def test_n_genes_in_output(self, fasta_dir, tmp_path):
        out = tmp_path / "out.h5"
        _run_surface_cmd(fasta_dir, out)
        import h5py
        with h5py.File(out, "r") as f:
            assert int(f.attrs["n_genes"]) == 3

    def test_taxon_names_in_output(self, fasta_dir, tmp_path):
        out = tmp_path / "out.h5"
        _run_surface_cmd(fasta_dir, out)
        _, meta = load_surface(out)
        assert set(meta["taxon_names"]) == {"A", "B", "C", "D"}

    def test_sample_arrays_present(self, fasta_dir, tmp_path):
        out = tmp_path / "out.h5"
        _run_surface_cmd(fasta_dir, out)
        surfs, _ = load_surface(out)
        for s in surfs:
            assert len(s.lambda1) > 0
            assert len(s.lambda2) == len(s.lambda1)

    def test_too_few_alignments_exits(self, fasta_dir, tmp_path):
        parser = _build_parser()
        fa = str(fasta_dir / "geneA.fasta")
        fb = str(fasta_dir / "geneB.fasta")
        args = parser.parse_args([
            "surface", fa, fb, str(tmp_path / "out.h5"),
            "--n-chains", "1", "--n-rounds", "2", "--steps-per-round", "3",
            "--n-probe", "4", "--n-max", "8",
        ])
        with pytest.raises(SystemExit) as exc:
            args.func(args)
        assert exc.value.code == 1

    def test_too_many_alignments_exits(self, fasta_dir, tmp_path):
        # TODO: remove this test when multi-triplet surface support is implemented.
        parser = _build_parser()
        fa = str(fasta_dir / "geneA.fasta")
        fb = str(fasta_dir / "geneB.fasta")
        fc = str(fasta_dir / "geneC.fasta")
        args = parser.parse_args([
            "surface", fa, fb, fc, fa, str(tmp_path / "out.h5"),
            "--n-chains", "1", "--n-rounds", "2", "--steps-per-round", "3",
            "--n-probe", "4", "--n-max", "8",
        ])
        with pytest.raises(SystemExit) as exc:
            args.func(args)
        assert exc.value.code == 1

    def test_device_cuda_runs_end_to_end(self, fasta_dir, tmp_path):
        """--device cuda must run without error when CUDA is available."""
        try:
            from numba import cuda as _cuda
            if not _cuda.is_available():
                pytest.skip("CUDA not available")
        except Exception:
            pytest.skip("CUDA not available")
        from hifuku.surface import load_surface
        out = tmp_path / "surf_cuda.h5"
        parser = _build_parser()
        fa = str(fasta_dir / "geneA.fasta")
        fb = str(fasta_dir / "geneB.fasta")
        fc = str(fasta_dir / "geneC.fasta")
        args = parser.parse_args([
            "surface", fa, fb, fc, str(out),
            "--device", "cuda",
            "--n-chains", "2", "--n-rounds", "2", "--steps-per-round", "3",
            "--n-probe", "4", "--n-max", "8",
        ])
        args.func(args)
        assert out.exists()
        surfs, meta = load_surface(out)
        assert len(surfs) == 3
        assert surfs[0].n_chains == 2


# ---------------------------------------------------------------------------
# inspect tests for 2D surface files (Step C3)

@pytest.fixture(scope="module")
def surface_h5(fasta_dir, tmp_path_factory):
    """A surface HDF5 produced by 'hifuku surface' for use across C3 tests."""
    out = tmp_path_factory.mktemp("inspect_surface") / "surf.h5"
    _run_surface_cmd(fasta_dir, out)
    return out


def _run_inspect_cmd(surface_h5, extra_args=None, capture=True):
    """Run 'hifuku inspect' on a surface HDF5 and optionally capture stdout."""
    parser = _build_parser()
    argv = ["inspect", str(surface_h5)]
    if extra_args:
        argv.extend(extra_args)
    args = parser.parse_args(argv)
    if capture:
        import sys
        buf = io.StringIO()
        old = sys.stdout
        sys.stdout = buf
        try:
            args.func(args)
        finally:
            sys.stdout = old
        return buf.getvalue()
    args.func(args)
    return ""


class TestInspectSurface:
    def test_json_parses(self, surface_h5):
        out = _run_inspect_cmd(surface_h5, ["--json"])
        data = json.loads(out)
        assert isinstance(data, dict)

    def test_json_gene_count(self, surface_h5):
        out = _run_inspect_cmd(surface_h5, ["--json"])
        data = json.loads(out)
        assert data["n_genes"] == 3

    def test_json_triplet_count(self, surface_h5):
        out = _run_inspect_cmd(surface_h5, ["--json"])
        data = json.loads(out)
        assert data["n_triplets"] == 1

    def test_json_gene_labels(self, surface_h5):
        out = _run_inspect_cmd(surface_h5, ["--json"])
        data = json.loads(out)
        labels = [g["label"] for g in data["genes"]]
        assert labels == ["geneA", "geneB", "geneC"]

    def test_json_schema_version(self, surface_h5):
        out = _run_inspect_cmd(surface_h5, ["--json"])
        data = json.loads(out)
        assert data["schema_version"] == 8

    def test_json_field_type(self, surface_h5):
        out = _run_inspect_cmd(surface_h5, ["--json"])
        data = json.loads(out)
        assert data["field_type"] == "2d"

    def test_json_anchor_triangle_keys(self, surface_h5):
        out = _run_inspect_cmd(surface_h5, ["--json"])
        data = json.loads(out)
        at = data["anchor_triangle"]
        for key in ("Q", "d12", "d13", "d23", "B_frac_12", "B_frac_13", "B_frac_23"):
            assert key in at

    def test_json_per_gene_keys(self, surface_h5):
        out = _run_inspect_cmd(surface_h5, ["--json"])
        data = json.loads(out)
        required = {
            "n_samples", "acceptance_rate", "logL_min", "logL_mean", "logL_max",
            "converged", "interior_final", "footprint_final", "planar_fidelity", "off_chart_frac",
            "gdop_mean", "gdop_p50", "gdop_p90", "exploration_ratio",
        }
        for gene in data["genes"]:
            for k in required:
                assert k in gene, f"missing key {k!r} in gene {gene['label']!r}"

    def test_json_n_taxa(self, surface_h5):
        out = _run_inspect_cmd(surface_h5, ["--json"])
        data = json.loads(out)
        assert data["n_taxa"] == 4

    def test_json_off_chart_frac_in_range(self, surface_h5):
        out = _run_inspect_cmd(surface_h5, ["--json"])
        data = json.loads(out)
        for gene in data["genes"]:
            v = gene["off_chart_frac"]
            assert v is None or 0.0 <= v <= 1.0

    def test_json_acceptance_rate_in_range(self, surface_h5):
        out = _run_inspect_cmd(surface_h5, ["--json"])
        data = json.loads(out)
        for gene in data["genes"]:
            v = gene["acceptance_rate"]
            assert v is None or 0.0 <= v <= 1.0

    def test_text_output_contains_gene_labels(self, surface_h5):
        out = _run_inspect_cmd(surface_h5)
        for label in ("geneA", "geneB", "geneC"):
            assert label in out

    def test_text_output_contains_schema(self, surface_h5):
        out = _run_inspect_cmd(surface_h5)
        assert "v8" in out

    def test_missing_file_raises(self, tmp_path):
        parser = _build_parser()
        args = parser.parse_args(["inspect", str(tmp_path / "nope.h5")])
        with pytest.raises(Exception):
            args.func(args)

    def test_inspect_handles_2d_file(self, surface_h5):
        # 'hifuku inspect' on a 2D surface file should route to the 2D path.
        out = _run_inspect_cmd(surface_h5, ["--json"])
        data = json.loads(out)
        assert data["n_genes"] == 3
