import marimo

__generated_with = "0.23.15"
app = marimo.App(width="medium")


@app.cell
def _(mo):
    mo.md(r"""
    # Synthetic dataset for the illumination demo

    This notebook generates the three-gene synthetic dataset that the
    illumination notebook surveys.  A common base tree is perturbed by
    nearest-neighbor interchanges into three related topologies, and AliSim
    simulates a JC69 alignment along each.  The trees and alignments cache to
    the shipped run of the study `survey-v019`.  Every step is idempotent: it skips when the
    cached file is already present, so re-running the notebook is safe.
    """)
    return


@app.cell
def _():

    import marimo as mo
    import subprocess
    import random as stdlib_random
    from pathlib import Path

    import dendropy
    from dendropy.simulate import treesim as dendropy_treesim

    return (
        Path,
        dendropy,
        dendropy_treesim,
        mo,
        stdlib_random,
        subprocess,
    )


@app.cell
def _(Path):

    DATA_DIR = Path("studies/survey-v019/results_trees/20260730T063953Z")
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    IQTREE  = "iqtree"
    SEED    = 42
    N_TAXA  = 12
    N_SITES = 500
    MODEL   = "JC"

    # gene specs: (name, n_nni, nni_seed, branch_scale)
    GENE_SPECS = [
        ("geneA", 0,    0, 1.00),
        ("geneB", 2, 1001, 1.00),
        ("geneC", 4, 2002, 1.00),
    ]

    return DATA_DIR, GENE_SPECS, IQTREE, MODEL, N_SITES, N_TAXA, SEED


@app.cell
def _(mo):
    mo.md(r"""
    ## Base tree and source topologies

    A birth-death tree of 12 taxa, with every branch length set to a uniform
    0.10, is the common base.  Each gene's source topology is the base tree
    perturbed by a fixed number of nearest-neighbor interchanges: 0 for `geneA`
    (the base itself), 2 for `geneB`, and 4 for `geneC`.  The perturbation swaps
    a random internal subtree with one of its aunts and carries the branch
    lengths across, so the three topologies differ only in a few splits.  The
    trees write to `DATA_DIR` as `<gene>_src.treefile`.
    """)
    return


@app.cell
def _(
    DATA_DIR,
    GENE_SPECS,
    N_TAXA,
    SEED,
    dendropy,
    dendropy_treesim,
    mo,
    stdlib_random,
):

    def _uniform_base(n_taxa, seed, blen=0.10):
        _tns  = dendropy.TaxonNamespace([f"T{i:02d}" for i in range(1, n_taxa + 1)])
        _tree = dendropy_treesim.birth_death_tree(
            birth_rate=1.0, death_rate=0.0,
            num_extant_tips=n_taxa, taxon_namespace=_tns,
            rng=stdlib_random.Random(seed),
        )
        for _e in _tree.preorder_edge_iter():
            if _e.length is not None:
                _e.length = blen
        return _tree


    def _nni_perturb(tree_nwk, n_nni, nni_seed, blen_scale):
        _tns  = dendropy.TaxonNamespace()
        _tree = dendropy.Tree.get(data=tree_nwk, schema="newick", taxon_namespace=_tns)
        _rng  = stdlib_random.Random(nni_seed)
        for _ in range(n_nni):
            _iedges = [
                (nd, nd.parent_node)
                for nd in _tree.preorder_node_iter()
                if (nd.parent_node is not None and nd.is_internal()
                    and nd.parent_node.is_internal())
            ]
            if not _iedges:
                break
            _v, _u = _rng.choice(_iedges)
            _sibs = [c for c in _u.child_nodes() if c is not _v]
            _vchs = list(_v.child_nodes())
            if not _sibs or not _vchs:
                continue
            _sib, _vc = _rng.choice(_sibs), _rng.choice(_vchs)
            _sel, _vel = _sib.edge.length, _vc.edge.length
            _u.remove_child(_sib);  _v.remove_child(_vc)
            _u.add_child(_vc);      _v.add_child(_sib)
            _vc.edge.length = _sel; _sib.edge.length = _vel
        if blen_scale != 1.0:
            for _e in _tree.preorder_edge_iter():
                if _e.length is not None:
                    _e.length *= blen_scale
        return _tree.as_string(schema="newick").strip()


    _base_path = DATA_DIR / "base.treefile"
    if not _base_path.exists():
        _bt = _uniform_base(N_TAXA, SEED)
        _bt.write(path=str(_base_path), schema="newick")
    base_nwk = _base_path.read_text().strip()

    src_tree_paths = {}
    _logs = []
    for _name, _n_nni, _nseed, _bscale in GENE_SPECS:
        _p = DATA_DIR / f"{_name}_src.treefile"
        if not _p.exists():
            _nwk = _nni_perturb(base_nwk, _n_nni, _nseed, _bscale)
            _p.write_text(_nwk + "\n")
            _logs.append(f"generated {_p.name}")
        else:
            _logs.append(f"cached {_p.name}")
        src_tree_paths[_name] = _p

    mo.md("Source trees: " + " | ".join(_logs))

    return (src_tree_paths,)


@app.cell
def _(mo):
    mo.md(r"""
    ## Simulated alignments

    AliSim simulates a JC69 alignment of 500 sites along each source topology
    with a fixed seed, so the alignments are reproducible.  Each alignment
    writes to `DATA_DIR` as `<gene>.fa`.  The illumination notebook loads these
    three files directly.
    """)
    return


@app.cell
def _(
    DATA_DIR,
    GENE_SPECS,
    IQTREE,
    MODEL,
    N_SITES,
    SEED,
    mo,
    src_tree_paths,
    subprocess,
):

    fasta_paths = {}
    _logs = []
    for _name, *_ in GENE_SPECS:
        _fa = DATA_DIR / f"{_name}.fa"
        if not _fa.exists():
            _pfx = str(DATA_DIR / _name)
            _r = subprocess.run(
                [IQTREE, "--alisim", _pfx, "-m", MODEL,
                 "-t", str(src_tree_paths[_name]),
                 "--length", str(N_SITES), "--seqtype", "DNA",
                 "-af", "fasta", "--seed", str(SEED)],
                capture_output=True, text=True,
            )
            if _r.returncode != 0:
                raise RuntimeError(f"AliSim failed for {_name}:\n{_r.stderr}")
            _logs.append(f"simulated {_fa.name}")
        else:
            _logs.append(f"cached {_fa.name}")
        fasta_paths[_name] = _fa

    mo.md("Alignments: " + " | ".join(_logs))

    return (fasta_paths,)


if __name__ == "__main__":
    app.run()
