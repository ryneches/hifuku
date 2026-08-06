# Survey IO Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give the elite-archive survey engine a `survey` command, an `inspect` command, a fresh self-contained HDF5 format, and a science-facing Python read/write API.

**Architecture:** A new `survey_io.py` module owns HDF5 read and write plus small read-only containers (`Survey`, `Chart`, `GeneInfo`). `EliteArchive` gains lazy elite-tree access so a loaded survey is fast to open. The `survey` and `inspect` sub-commands go on the existing `cli.py` skeleton. Design in `PLAN_SURVEY_IO.md`.

**Tech Stack:** Python, h5py, numpy, numba.cuda (survey), pytest.

## Global Constraints

- American English in all code, comments, docstrings. No em-dashes in prose.
- Tuning constants live in `constants.py`, never inline.
- Schema is `field_type="survey"`, `schema_version=1`. Do not reuse the atticked v8 surface schema.
- The `survey` command requires exactly three alignments; any other count is a clear error.
- The chart owns its metric; the metric `w/c_ref/r_ref` is a chart attribute in the file.
- float32 partials with per-node rescaling; numba.cuda only; never edit `env.lock`.
- Reference (read-only) patterns: `attic/old-engines/src/surface.py` (`save_surface`, `load_surface`, `_provenance`), `attic/old-engines/src/cli.py` (`_cmd_surface`, model/device resolution).

---

### Task 1: Lazy elite-tree access on EliteArchive

**Files:**
- Modify: `src/hifuku/archive.py` (the `Elite` dataclass and the `EliteArchive` dataclass)
- Test: `tests/test_archive_lazy_trees.py`

**Interfaces:**
- Consumes: `Elite(logL: float, tree, z: float)`, `EliteArchive` with `elites: dict[(i,j) -> Elite]`, `taxon_table`.
- Produces: `Elite.tree` typed `HifukuTree | None`; `EliteArchive.tree_source: dict | None` field; `EliteArchive.tree_at(key) -> HifukuTree`; `EliteArchive.trees() -> Iterator[tuple[tuple[int,int], HifukuTree]]`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_archive_lazy_trees.py
import numpy as np
from hifuku.archive import Elite, EliteArchive
from hifuku.taxa import TaxonTable
from hifuku.tree_io import read_tree


def _tt_and_newick():
    tt = TaxonTable()
    nwk = "((A:0.1,B:0.1):0.05,(C:0.1,D:0.1):0.05);"
    read_tree(nwk, tt, from_string=True)   # registers A,B,C,D
    return tt, nwk


def test_tree_at_materializes_from_source():
    tt, nwk = _tt_and_newick()
    arch = EliteArchive(taxon_table=tt, tree_source={(0, 0): nwk})
    arch.elites[(0, 0)] = Elite(logL=-10.0, tree=None, z=0.0)
    arch.keys.append((0, 0))
    t = arch.tree_at((0, 0))
    assert t.n_leaves == 4
    assert t.global_leaf_indices is not None
    # cached: same object on second call
    assert arch.tree_at((0, 0)) is t
    assert arch.elites[(0, 0)].tree is t


def test_tree_at_returns_live_tree_when_present():
    tt, nwk = _tt_and_newick()
    live = read_tree(nwk, tt, from_string=True)
    arch = EliteArchive(taxon_table=tt)
    arch.elites[(1, 2)] = Elite(logL=-5.0, tree=live, z=0.1)
    arch.keys.append((1, 2))
    assert arch.tree_at((1, 2)) is live


def test_trees_generator_yields_all():
    tt, nwk = _tt_and_newick()
    arch = EliteArchive(taxon_table=tt, tree_source={(0, 0): nwk, (0, 1): nwk})
    arch.elites[(0, 0)] = Elite(-1.0, None, 0.0)
    arch.elites[(0, 1)] = Elite(-2.0, None, 0.0)
    arch.keys.extend([(0, 0), (0, 1)])
    got = dict(arch.trees())
    assert set(got) == {(0, 0), (0, 1)}
    assert all(t.n_leaves == 4 for t in got.values())
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_archive_lazy_trees.py -q`
Expected: FAIL (`TypeError` on unexpected `tree_source`, or `AttributeError: tree_at`).

- [ ] **Step 3: Write minimal implementation**

In `src/hifuku/archive.py`, change the `Elite` tree annotation to allow `None`:

```python
@dataclass
class Elite:
    """The best tree found in one niche.  ``z`` is the out-of-plane residual.

    ``tree`` is None for an elite loaded from disk until its niche is touched;
    see ``EliteArchive.tree_at``.
    """

    logL: float
    tree: "HifukuTree | None"
    z: float
```

Add a `tree_source` field to `EliteArchive` (place it next to `metric`):

```python
    tree_source: object = field(default=None, repr=False)   # dict (i,j) -> newick, for loaded archives
```

Add the accessors as methods on `EliteArchive`:

```python
    def tree_at(self, key):
        """Return the elite tree at niche ``key``, parsing its stored newick on
        first access.  For a live archive the tree is already present; for a
        loaded archive it is materialized from ``tree_source`` and cached."""
        elite = self.elites[key]
        if elite.tree is not None:
            return elite.tree
        if self.tree_source is None or key not in self.tree_source:
            raise KeyError(f"no tree available for niche {key}")
        from hifuku.tree_io import read_tree
        t = read_tree(self.tree_source[key], self.taxon_table, from_string=True)
        _set_global_leaf_indices(t, self.taxon_table)
        elite.tree = t
        return t

    def trees(self):
        """Iterate ``((i, j), HifukuTree)`` over all elites, parsing lazily."""
        for key in self.keys:
            yield key, self.tree_at(key)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_archive_lazy_trees.py -q`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add src/hifuku/archive.py tests/test_archive_lazy_trees.py
git commit -m "Add lazy elite-tree access to EliteArchive (tree_at, trees)"
```

---

### Task 2: Provenance and checksum helpers

**Files:**
- Create: `src/hifuku/survey_io.py`
- Test: `tests/test_survey_io.py`

**Interfaces:**
- Produces: `_provenance(device: str, author: str | None) -> dict`; `_sha256(path) -> str`; module constants `_SCHEMA_VERSION = 1`, `_FIELD_TYPE = "survey"`, `_STR_DTYPE`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_survey_io.py
from hifuku import survey_io


def test_provenance_has_required_fields():
    p = survey_io._provenance(device="cpu", author=None)
    for k in ("author", "hostname", "os", "python_version", "numba_version",
              "cuda_version", "hifuku_version", "git_sha", "timestamp", "argv"):
        assert k in p and isinstance(p[k], str)
    assert p["cuda_version"] == "cpu"          # device="cpu"


def test_provenance_author_override():
    assert survey_io._provenance("cpu", "ada")["author"] == "ada"


def test_sha256_of_file(tmp_path):
    f = tmp_path / "a.txt"
    f.write_bytes(b"hello")
    import hashlib
    assert survey_io._sha256(f) == hashlib.sha256(b"hello").hexdigest()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_survey_io.py -q`
Expected: FAIL (`ModuleNotFoundError: hifuku.survey_io`).

- [ ] **Step 3: Write minimal implementation**

```python
# src/hifuku/survey_io.py
"""Read and write elite-archive survey files (HDF5) and their containers.

The file is self-contained: it stores every niche's elite tree, the chart and
its metric, the shared taxon namespace, and provenance.  See PLAN_SURVEY_IO.md.
"""
from __future__ import annotations

import datetime
import getpass
import hashlib
import platform
import socket
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np

_SCHEMA_VERSION = 1
_FIELD_TYPE = "survey"
_STR_DTYPE = h5py.string_dtype(encoding="utf-8")


def _sha256(path) -> str:
    """SHA-256 hex digest of a file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True,
            cwd=Path(__file__).parent,
        )
        return out.stdout.strip() if out.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def _provenance(device: str, author: str | None) -> dict:
    """Run-environment metadata for the ``/provenance`` group."""
    try:
        from hifuku._version import __version__ as hv
    except Exception:
        hv = "unknown"
    import numba
    cuda_version = "cpu"
    if device != "cpu":
        try:
            from numba import cuda
            ctx = cuda.current_context()
            name = ctx.device.name
            name = name.decode() if isinstance(name, bytes) else str(name)
            cuda_version = f"{cuda.runtime.get_version()} ({name})"
        except Exception:
            cuda_version = "unknown"
    return {
        "author": author or getpass.getuser(),
        "hostname": socket.gethostname(),
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "numba_version": numba.__version__,
        "cuda_version": cuda_version,
        "hifuku_version": hv,
        "git_sha": _git_sha(),
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "argv": " ".join(sys.argv),
    }
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_survey_io.py -q`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add src/hifuku/survey_io.py tests/test_survey_io.py
git commit -m "Add survey_io provenance and checksum helpers"
```

---

### Task 3: save_survey writes the HDF5 file

**Files:**
- Modify: `src/hifuku/survey_io.py`
- Test: `tests/test_survey_io.py`

**Interfaces:**
- Consumes: `AnchorTriangle` (`P1,P2,P3,r1,r2,r3,dist,qual,tree_metric` with `.w/.c_ref/.r_ref`), `ArchiveResult` (`archive`, `history`, `converged`, `halt_iter`), `TaxonTable.labels`, `HifukuTree.as_newick`.
- Produces: `save_survey(path, *, taxon_table, triangle, gene_labels, alignment_paths, results, model_label, device, seed, n_iters, description="", author=None) -> None`. `results` is a list of `ArchiveResult`, one per gene, aligned with `gene_labels`.

- [ ] **Step 1: Write the failing test**

```python
# add to tests/test_survey_io.py
import h5py
import numpy as np
from hifuku.survey_io import save_survey, _SCHEMA_VERSION


def _tiny_survey(tmp_path):
    """Build a 3-gene chart + 3 tiny archives on 4-taxon trees."""
    from hifuku.taxa import TaxonTable
    from hifuku.tree_io import read_tree
    from hifuku.anchor_triangle import AnchorTriangle
    from hifuku.archive import Elite, EliteArchive, ArchiveResult

    tt = TaxonTable()
    nwks = ["((A:0.1,B:0.1):0.05,(C:0.1,D:0.1):0.05);",
            "((A:0.1,C:0.1):0.05,(B:0.1,D:0.1):0.05);",
            "((A:0.1,D:0.1):0.05,(B:0.1,C:0.1):0.05);"]
    r = [read_tree(n, tt, from_string=True) for n in nwks]
    from hifuku.archive import _set_global_leaf_indices
    for t in r:
        _set_global_leaf_indices(t, tt)
    tri = AnchorTriangle.from_anchors(r[0], r[1], r[2])

    results = []
    for gi in range(3):
        arch = EliteArchive(cell=tri.dist[0, 1] * 0 + 0.02, origin=0.0,
                            anchors=tri, taxon_table=tt, metric=tri.tree_metric)
        arch.place((gi, 0), Elite(logL=-100.0 - gi, tree=r[gi], z=0.05))
        results.append(ArchiveResult(archive=arch,
                                     history=np.zeros((2, 5)),
                                     converged=True, halt_iter=1))
    return tt, tri, r, results


def test_save_survey_writes_schema(tmp_path):
    tt, tri, r, results = _tiny_survey(tmp_path)
    out = tmp_path / "s.h5"
    save_survey(out, taxon_table=tt, triangle=tri,
                gene_labels=["gA", "gB", "gC"],
                alignment_paths=[None, None, None],
                results=results, model_label="jc69", device="cpu",
                seed=0, n_iters=100, description="# note", author="ada")
    with h5py.File(out, "r") as f:
        assert int(f.attrs["schema_version"]) == _SCHEMA_VERSION
        assert str(f.attrs["field_type"]) == "survey"
        assert f.attrs["n_genes"] == 3 and f.attrs["n_charts"] == 1
        assert str(f.attrs["description"]) == "# note"
        assert f["namespace/taxa"].shape == (4,)
        assert set(f["genes"].keys()) == {"0", "1", "2"}
        c = f["charts/0"]
        assert c["P"].shape == (3, 2)
        assert c.attrs["metric_w"] == tri.tree_metric.w
        g0 = c["genes/0"]
        assert g0["niche_ij"].shape == (1, 2)
        assert g0["logL"].shape == (1,)
        assert g0["tree"].shape == (1,)
        assert str(f["provenance"].attrs["author"]) == "ada"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_survey_io.py::test_save_survey_writes_schema -q`
Expected: FAIL (`ImportError: cannot import name 'save_survey'`).

- [ ] **Step 3: Write minimal implementation**

Append to `src/hifuku/survey_io.py`:

```python
def save_survey(path, *, taxon_table, triangle, gene_labels, alignment_paths,
                results, model_label, device, seed, n_iters,
                description="", author=None) -> None:
    """Write a survey file: namespace, genes, anchor graph, one chart, the
    per-gene archives (with elite newick trees), and provenance.

    ``results`` is one ``ArchiveResult`` per gene, aligned with ``gene_labels``.
    """
    n_genes = len(gene_labels)
    m = triangle.tree_metric
    with h5py.File(path, "w") as f:
        f.attrs["schema_version"] = _SCHEMA_VERSION
        f.attrs["field_type"] = _FIELD_TYPE
        f.attrs["metric"] = "normalized_branch_score"
        f.attrs["seed"] = seed
        f.attrs["n_genes"] = n_genes
        f.attrs["n_charts"] = 1
        f.attrs["created"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        f.attrs["description"] = description

        f.create_dataset("namespace/taxa",
                         data=np.array(taxon_table.labels, dtype=object),
                         dtype=_STR_DTYPE)

        anchors = (triangle.r1, triangle.r2, triangle.r3)
        for i, (label, apath) in enumerate(zip(gene_labels, alignment_paths)):
            g = f.create_group(f"genes/{i}")
            g.attrs["label"] = label
            g.attrs["alignment_path"] = str(apath) if apath else ""
            g.attrs["alignment_sha256"] = _sha256(apath) if apath else ""
            g.create_dataset("nj_newick", data=anchors[i].as_newick(),
                             dtype=_STR_DTYPE)

        ag = f.create_group("anchor_graph")
        ag.attrs["anchor_gene_indices"] = np.arange(3, dtype=np.int32)
        ag.create_dataset("dist", data=triangle.dist.astype(np.float64))
        ag.create_dataset("qual", data=triangle.qual.astype(np.float64))

        c = f.create_group("charts/0")
        c.attrs["anchor_gene_indices"] = np.arange(3, dtype=np.int32)
        c.attrs["metric_w"] = float(m.w)
        c.attrs["c_ref"] = float(m.c_ref)
        c.attrs["r_ref"] = float(m.r_ref)
        c.attrs["cell"] = float(results[0].archive.cell)
        c.attrs["origin"] = float(results[0].archive.origin)
        from hifuku.anchor_triangle import triangle_quality
        Q, _, _ = triangle_quality(triangle.P1, triangle.P2, triangle.P3)
        c.attrs["Q"] = float(Q)
        c.create_dataset("P", data=np.stack(
            [triangle.P1, triangle.P2, triangle.P3]).astype(np.float64))

        for k, res in enumerate(results):
            arch = res.archive
            gk = c.create_group(f"genes/{k}")
            keys = list(arch.keys)
            gk.attrs["gene_index"] = k
            gk.attrs["n_filled"] = arch.n_filled
            gk.attrs["best_logL"] = arch.best_logL()
            gk.attrs["converged"] = int(res.converged)
            gk.attrs["halt_iter"] = int(res.halt_iter)
            gk.attrs["device"] = device
            gk.attrs["model"] = model_label
            gk.attrs["n_iters"] = int(n_iters)
            gk.attrs["seed"] = int(seed)
            niche = np.array(keys, dtype=np.int32).reshape(-1, 2)
            logL = np.array([arch.elites[key].logL for key in keys], dtype=np.float64)
            z = np.array([arch.elites[key].z for key in keys], dtype=np.float64)
            newick = np.array([arch.tree_at(key).as_newick() for key in keys],
                              dtype=object)
            gk.create_dataset("niche_ij", data=niche)
            gk.create_dataset("logL", data=logL)
            gk.create_dataset("z", data=z)
            gk.create_dataset("tree", data=newick, dtype=_STR_DTYPE,
                              compression="gzip")
            gk.create_dataset("history", data=res.history.astype(np.float64))

        prov = f.create_group("provenance")
        for key, val in _provenance(device, author).items():
            prov.attrs[key] = val
        rows = [[str(p) if p else "", _sha256(p) if p else ""]
                for p in alignment_paths]
        prov.create_dataset("inputs", data=np.array(rows, dtype=object),
                            dtype=_STR_DTYPE)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_survey_io.py::test_save_survey_writes_schema -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/hifuku/survey_io.py tests/test_survey_io.py
git commit -m "Add save_survey: write the survey HDF5 schema v1"
```

---

### Task 4: Survey/Chart/GeneInfo containers and load_survey

**Files:**
- Modify: `src/hifuku/survey_io.py`
- Test: `tests/test_survey_io.py`

**Interfaces:**
- Consumes: `save_survey` output; `AnchorTriangle`, `CBSMetric`, `EliteArchive`, `Elite`, `read_tree`, `_set_global_leaf_indices`, `triangle_quality`.
- Produces: `load_survey(path) -> Survey`. `Survey` has `.description: str`, `.provenance: dict`, `.genes: list[GeneInfo]`, `.charts: list[Chart]`, `.frame(backend="pandas")`. `Chart` has `.triangle: AnchorTriangle` and `.archive(gene) -> EliteArchive` (gene by label or index). `GeneInfo` has `.label, .nj_tree, .alignment_path, .alignment_sha256`.

- [ ] **Step 1: Write the failing test**

```python
# add to tests/test_survey_io.py
from hifuku.survey_io import load_survey
from hifuku.archive import EliteArchive


def test_load_survey_round_trips_map_and_chart(tmp_path):
    tt, tri, r, results = _tiny_survey(tmp_path)
    out = tmp_path / "s.h5"
    save_survey(out, taxon_table=tt, triangle=tri,
                gene_labels=["gA", "gB", "gC"], alignment_paths=[None, None, None],
                results=results, model_label="jc69", device="cpu", seed=0,
                n_iters=100, description="# note", author="ada")

    s = load_survey(out)
    assert s.description == "# note"
    assert s.provenance["author"] == "ada"
    assert [g.label for g in s.genes] == ["gA", "gB", "gC"]
    assert len(s.charts) == 1
    chart = s.charts[0]
    # chart reconstructed with the same metric
    assert chart.triangle.tree_metric.w == tri.tree_metric.w
    np.testing.assert_allclose(chart.triangle.dist, tri.dist)
    arch = chart.archive("gA")
    assert isinstance(arch, EliteArchive)
    assert arch.n_filled == 1
    # elite map restored
    (key,) = list(arch.keys)
    assert abs(arch.elites[key].logL - (-100.0)) < 1e-9
    # lazy tree materializes and matches leaf count
    assert arch.tree_at(key).n_leaves == 4


def test_load_survey_frame(tmp_path):
    tt, tri, r, results = _tiny_survey(tmp_path)
    out = tmp_path / "s.h5"
    save_survey(out, taxon_table=tt, triangle=tri, gene_labels=["gA", "gB", "gC"],
                alignment_paths=[None, None, None], results=results,
                model_label="jc69", device="cpu", seed=0, n_iters=100)
    df = load_survey(out).frame()
    assert set(["gene", "chart", "i", "j", "lam1", "lam2", "logL", "z"]).issubset(df.columns)
    assert len(df) == 3          # one elite per gene
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_survey_io.py -k load_survey -q`
Expected: FAIL (`ImportError: cannot import name 'load_survey'`).

- [ ] **Step 3: Write minimal implementation**

Append to `src/hifuku/survey_io.py`:

```python
from dataclasses import dataclass


def _s(x) -> str:
    return x.decode("utf-8") if isinstance(x, (bytes, bytearray)) else str(x)


@dataclass
class GeneInfo:
    label: str
    nj_tree: object            # HifukuTree
    alignment_path: str
    alignment_sha256: str


class Chart:
    """One reconstructed chart: its AnchorTriangle and per-gene archives."""

    def __init__(self, triangle, archives, labels):
        self.triangle = triangle
        self._archives = archives          # list[EliteArchive], gene order
        self._labels = labels              # list[str], gene order

    def archive(self, gene):
        """EliteArchive for a gene by label or integer index."""
        if isinstance(gene, int):
            return self._archives[gene]
        return self._archives[self._labels.index(gene)]


class Survey:
    """A loaded survey: genes, charts, provenance, and a tidy frame."""

    def __init__(self, description, provenance, genes, charts):
        self.description = description
        self.provenance = provenance
        self.genes = genes                 # list[GeneInfo]
        self.charts = charts               # list[Chart]

    def frame(self, backend="pandas"):
        from hifuku.utils import elite_frame  # per-archive tidy frame
        import numpy as np
        rows = []
        for ci, chart in enumerate(self.charts):
            for gi, gene in enumerate(self.genes):
                arch = chart._archives[gi]
                for key in arch.keys:
                    lam1, lam2 = arch.niche_center(key)
                    e = arch.elites[key]
                    rows.append((gene.label, ci, key[0], key[1],
                                 lam1, lam2, e.logL, e.z))
        cols = ["gene", "chart", "i", "j", "lam1", "lam2", "logL", "z"]
        if backend == "polars":
            import polars as pl
            return pl.DataFrame(rows, schema=cols, orient="row")
        import pandas as pd
        return pd.DataFrame(rows, columns=cols)


def load_survey(path) -> Survey:
    """Reconstruct a Survey from a survey HDF5 file (schema v1)."""
    from hifuku.taxa import TaxonTable
    from hifuku.tree_io import read_tree
    from hifuku.anchor_triangle import AnchorTriangle, CBSMetric
    from hifuku.archive import Elite, EliteArchive, _set_global_leaf_indices

    with h5py.File(path, "r") as f:
        if int(f.attrs.get("schema_version", 0)) != _SCHEMA_VERSION:
            raise ValueError(f"unsupported schema_version in {path}")
        description = _s(f.attrs.get("description", ""))
        provenance = {k: _s(v) for k, v in f["provenance"].attrs.items()}

        tt = TaxonTable()
        for label in f["namespace/taxa"][:]:
            tt.require(_s(label))

        genes = []
        gene_labels = []
        for i in range(int(f.attrs["n_genes"])):
            g = f[f"genes/{i}"]
            nj = read_tree(_s(g["nj_newick"][()]), tt, from_string=True)
            _set_global_leaf_indices(nj, tt)
            label = _s(g.attrs["label"])
            gene_labels.append(label)
            genes.append(GeneInfo(label, nj, _s(g.attrs["alignment_path"]),
                                  _s(g.attrs["alignment_sha256"])))

        charts = []
        for ci in range(int(f.attrs["n_charts"])):
            c = f[f"charts/{ci}"]
            idx = np.asarray(c.attrs["anchor_gene_indices"])
            r = [genes[int(j)].nj_tree for j in idx]
            metric = CBSMetric(w=float(c.attrs["metric_w"]),
                               c_ref=float(c.attrs["c_ref"]),
                               r_ref=float(c.attrs["r_ref"]))
            P = c["P"][:]
            tri = AnchorTriangle(P1=P[0], P2=P[1], P3=P[2],
                                 r1=r[0], r2=r[1], r3=r[2],
                                 dist=f["anchor_graph/dist"][:],
                                 qual=f["anchor_graph/qual"][:],
                                 metric=metric)
            cell = float(c.attrs["cell"])
            origin = float(c.attrs["origin"])
            archives = []
            for k in range(len(gene_labels)):
                gk = c[f"genes/{k}"]
                niche = gk["niche_ij"][:]
                logL = gk["logL"][:]
                z = gk["z"][:]
                newick = gk["tree"][:]
                src = {}
                arch = EliteArchive(cell=cell, origin=origin, anchors=tri,
                                    taxon_table=tt, metric=metric, tree_source=src)
                for row in range(niche.shape[0]):
                    key = (int(niche[row, 0]), int(niche[row, 1]))
                    arch.elites[key] = Elite(float(logL[row]), None, float(z[row]))
                    arch.keys.append(key)
                    src[key] = _s(newick[row])
                archives.append(arch)
            charts.append(Chart(tri, archives, gene_labels))

    return Survey(description, provenance, genes, charts)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_survey_io.py -q`
Expected: PASS (all survey_io tests).

- [ ] **Step 5: Commit**

```bash
git add src/hifuku/survey_io.py tests/test_survey_io.py
git commit -m "Add load_survey and the Survey/Chart/GeneInfo containers"
```

---

### Task 5: The `survey` CLI command

**Files:**
- Modify: `src/hifuku/cli.py`
- Test: `tests/test_cli_survey.py`

**Interfaces:**
- Consumes: `load_alignment`, `peek_seq_type`, `nj_tree`, `AnchorTriangle.from_anchors`, `run_archive`, `run_archive_gpu`, `save_survey`.
- Produces: `_resolve_model(name, seq_type) -> (model, label)`; `_cmd_survey(args)`; the `survey` sub-parser on `build_parser`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_cli_survey.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_cli_survey.py -q`
Expected: FAIL (`argument ...: invalid choice: 'survey'` or `SystemExit` for unknown command).

- [ ] **Step 3: Write minimal implementation**

In `src/hifuku/cli.py`, add the model resolver and command, and register the sub-parser in `build_parser`:

```python
def _resolve_model(name, seq_type):
    from hifuku.substitution import jc69, lg, wag, jtt, gtr
    if name == "auto":
        return (jc69(), "jc69 (auto)") if seq_type == "DNA" else (lg(), "lg (auto)")
    table = {"jc69": jc69, "lg": lg, "wag": wag, "jtt": jtt}
    if name in table:
        return table[name](), name
    raise SystemExit(f"error: unsupported --model {name!r}")


def _cmd_survey(args):
    import sys
    from hifuku.alignment import load_alignment, peek_seq_type
    from hifuku.anchor_triangle import AnchorTriangle
    from hifuku.nj import nj_tree
    from hifuku.taxa import TaxonTable
    from hifuku.survey_io import save_survey

    paths = args.alignments
    if len(paths) != 3:
        print("error: survey requires exactly three alignments (three anchors).",
              file=sys.stderr)
        sys.exit(1)

    device = args.device
    if device == "cuda":
        from numba import cuda
        if not cuda.is_available():
            print("warning: CUDA unavailable; falling back to CPU.", file=sys.stderr)
            device = "cpu"

    tt = TaxonTable()
    alns = [load_alignment(p, tt) for p in paths]
    model, model_label = _resolve_model(args.model, peek_seq_type(paths[0]))
    anchors = [nj_tree(a, tt) for a in alns]
    r1, r2, r3 = anchors
    try:
        triangle = AnchorTriangle.from_anchors(r1, r2, r3, w=args.w)
    except ValueError as exc:
        print(f"error: anchor validation failed:\n  {exc}", file=sys.stderr)
        sys.exit(1)

    if args.relabel == "gene-N":
        labels = [f"gene-{i}" for i in range(3)]
    else:
        labels = [Path(p).stem for p in paths]

    results = []
    for i, aln in enumerate(alns):
        if device == "cuda":
            from hifuku.gpu_walk import run_archive_gpu
            res = run_archive_gpu(r1, r2, r3, aln, model, [anchors[i]], triangle,
                                  tt, cell=args.cell, seed=args.seed,
                                  n_iters=args.n_iters, logl_margin=args.logl_margin)
        else:
            from hifuku.archive import run_archive
            res = run_archive(r1, r2, r3, aln, model, [anchors[i]], triangle, tt,
                              cell=args.cell, seed=args.seed, n_iters=args.n_iters,
                              logl_margin=args.logl_margin)
        results.append(res)

    save_survey(args.output, taxon_table=tt, triangle=triangle,
                gene_labels=labels, alignment_paths=paths, results=results,
                model_label=model_label, device=device, seed=args.seed,
                n_iters=args.n_iters, description=args.description,
                author=args.author)
    print(f"wrote {args.output}: 3 genes, 1 chart, "
          f"{sum(r.archive.n_filled for r in results)} elites.")
```

In `build_parser`, after `add_subparsers(...)` (capture it as `sub`), register:

```python
    from hifuku.constants import ARCHIVE_CELL, ARCHIVE_N_ITERS, ARCHIVE_LOGL_MARGIN, METRIC_W
    p = sub.add_parser("survey", help="Survey three genes into one chart (HDF5).")
    p.add_argument("alignments", nargs="+", help="exactly three FASTA alignments")
    p.add_argument("output", help="output survey file (.h5)")
    p.add_argument("--model", default="auto",
                   choices=["auto", "jc69", "lg", "wag", "jtt"])
    p.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    p.add_argument("--w", type=float, default=METRIC_W)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-iters", type=int, default=ARCHIVE_N_ITERS, dest="n_iters")
    p.add_argument("--logl-margin", type=float, default=ARCHIVE_LOGL_MARGIN,
                   dest="logl_margin")
    p.add_argument("--cell", type=float, default=ARCHIVE_CELL)
    p.add_argument("--relabel", default="stems", choices=["stems", "gene-N"])
    p.add_argument("--author", default=None)
    p.add_argument("--description", default="")
    p.set_defaults(func=_cmd_survey)
```

Note: `build_parser` must keep a reference to the subparsers object. If it currently reads `parser.add_subparsers(...)` without assigning, change it to `sub = parser.add_subparsers(dest="command", metavar="<command>")`.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_cli_survey.py -q`
Expected: PASS (`test_survey_requires_three_alignments` always; `test_survey_writes_loadable_file` when the dataset is present).

- [ ] **Step 5: Commit**

```bash
git add src/hifuku/cli.py tests/test_cli_survey.py
git commit -m "Add the survey CLI command"
```

---

### Task 6: The `inspect` CLI command

**Files:**
- Modify: `src/hifuku/cli.py`
- Test: `tests/test_cli_survey.py`

**Interfaces:**
- Consumes: `load_survey`.
- Produces: `_cmd_inspect(args)`; the `inspect` sub-parser.

- [ ] **Step 1: Write the failing test**

```python
# add to tests/test_cli_survey.py
def test_inspect_prints_summary(tmp_path, capsys):
    # build a tiny survey directly, then inspect it
    from tests.test_survey_io import _tiny_survey   # reuse the fixture builder
    from hifuku.survey_io import save_survey
    tt, tri, r, results = _tiny_survey(tmp_path)
    out = tmp_path / "s.h5"
    save_survey(out, taxon_table=tt, triangle=tri, gene_labels=["gA", "gB", "gC"],
                alignment_paths=[None, None, None], results=results,
                model_label="jc69", device="cpu", seed=0, n_iters=100,
                description="hello", author="ada")
    from hifuku.cli import main
    main(["inspect", str(out)])
    text = capsys.readouterr().out
    assert "hello" in text and "gA" in text and "author" in text.lower()
    assert "n_filled" in text or "filled" in text.lower()
```

If importing `tests.test_survey_io` is awkward, inline a minimal builder in this test instead; the assertion targets are what matter.

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_cli_survey.py::test_inspect_prints_summary -q`
Expected: FAIL (unknown command `inspect`).

- [ ] **Step 3: Write minimal implementation**

Add to `src/hifuku/cli.py`:

```python
def _cmd_inspect(args):
    from hifuku.survey_io import load_survey
    s = load_survey(args.file)
    print(f"description: {s.description or '(none)'}")
    print("provenance:")
    for k in ("author", "hostname", "os", "python_version", "numba_version",
              "cuda_version", "hifuku_version", "git_sha", "timestamp"):
        print(f"  {k}: {s.provenance.get(k, '')}")
    print(f"namespace: {len(s.genes[0].nj_tree.names) if s.genes else 0} taxa (per anchor)")
    print("genes:")
    for g in s.genes:
        print(f"  {g.label}: {g.alignment_path or '(no path)'}  sha={g.alignment_sha256[:12]}")
    for ci, chart in enumerate(s.charts):
        tri = chart.triangle
        m = tri.tree_metric
        print(f"chart {ci}: w={m.w:g} c_ref={m.c_ref:.4g} r_ref={m.r_ref:.4g}")
        for g in s.genes:
            a = chart.archive(g.label)
            print(f"  {g.label}: n_filled={a.n_filled}  best_logL={a.best_logL():.2f}")
```

Register the sub-parser in `build_parser`:

```python
    pi = sub.add_parser("inspect", help="Print a summary of a survey file.")
    pi.add_argument("file", help="survey HDF5 written by 'hifuku survey'")
    pi.set_defaults(func=_cmd_inspect)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_cli_survey.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/hifuku/cli.py tests/test_cli_survey.py
git commit -m "Add the inspect CLI command"
```

---

### Task 7: API docs page and nav

**Files:**
- Create: `docs/api/survey_io.md`
- Modify: `mkdocs.yml`
- Test: manual (`mkdocs build`)

**Interfaces:** none (documentation).

- [ ] **Step 1: Write the doc page**

```markdown
# Survey IO

Read and write survey files, the self-contained HDF5 output of `hifuku survey`.
The `--description` field takes a free-form note; markdown is recommended.

::: hifuku.survey_io.save_survey

::: hifuku.survey_io.load_survey
```

- [ ] **Step 2: Add to the nav**

In `mkdocs.yml`, under `- API Reference:`, after `Offline Chart Analysis`:

```yaml
    - Survey IO: api/survey_io.md
```

- [ ] **Step 3: Build the docs**

Run: `python -m mkdocs build -q`
Expected: build succeeds with no missing-reference warnings for `survey_io`.

- [ ] **Step 4: Commit**

```bash
git add docs/api/survey_io.md mkdocs.yml
git commit -m "Document the survey IO module"
```

---

### Task 8: Green gate and record the decision

**Files:**
- Modify: `DECISIONS.md`
- Modify: `PLAN_CLEANUP.md` (mark section 4 done)

- [ ] **Step 1: Run the full suite**

Run: `python -m pytest tests/ -q -p no:cacheprovider`
Expected: PASS (all tests, including the new survey_io and CLI tests).

- [ ] **Step 2: Record the decision**

Append a `## D-075 - Survey command and archive HDF5 schema` entry to `DECISIONS.md` (what, why, measured, correctness), in the existing style. Mark PLAN_CLEANUP.md section 4 complete.

- [ ] **Step 3: Commit**

```bash
git add DECISIONS.md PLAN_CLEANUP.md
git commit -m "Record the survey command and HDF5 schema (D-075); close PLAN_CLEANUP §4"
```

---

## Self-Review

**Spec coverage:** survey command (Task 5), inspect (Task 6), schema v1 with tiers (Task 3), provenance + author + inputs (Task 2/3), description root attr (Task 3), load API with Survey/Chart/GeneInfo + frame + reconstructed EliteArchive (Task 4), lazy trees tree_at/trees (Task 1), module layout survey_io.py (Tasks 2-4), docs (Task 7), testing (each task), future work (out of scope, unchanged). Covered.

**Placeholder scan:** every code step shows complete code; no TBD/TODO. Task 8 Step 2 references the existing DECISIONS style rather than inlining the full prose, which is acceptable for a ledger entry the author writes in-voice.

**Type consistency:** `save_survey(..., results=[ArchiveResult], gene_labels, alignment_paths, ...)`; `load_survey -> Survey`; `Survey.charts[i].archive(label) -> EliteArchive`; `EliteArchive.tree_at(key) -> HifukuTree`; `_provenance(device, author) -> dict`. Names match across tasks.
