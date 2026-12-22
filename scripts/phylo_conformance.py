"""Write the conformance fixtures of the JavaScript package @hifuku/phylo.

``make fixtures`` runs this script and ``scripts/exact_conformance.py``.  No
other target runs it: the fixtures are committed, and
``tests/test_phylo_conformance.py`` fails while they differ from what this
script writes.

Each fixture holds inputs and the outputs of the Hifuku function that a
module of the package matches, with the versions of Python and numpy that
computed them.  The fixtures are in ``packages/phylo/conformance/`` and are
part of the package, so its tests need nothing else of Hifuku.

    python scripts/phylo_conformance.py
"""
from __future__ import annotations

import json
import math
import platform
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "packages" / "phylo" / "conformance"


def _reference() -> dict:
    return {"python": platform.python_version(), "numpy": np.__version__}


# -- Newick -------------------------------------------------------------------

#: Texts at the edges of the format: the cases of tests/test_newick_parser_edges.py
#: and tests/test_newick_labels.py, and more of the same kind.
_EDGE_TEXTS = [
    "(A:0.1 ,B:0.2)", "(A:1.,B:.5)", "('a''b':1,'unterminated:2,C:3)", "(A,B,C,D,E)",
    "((A,B)x:1e-3,(C,D)'y z':2E+1)[&c]root_label", "(A:1[&x=1],B[c]:2)",
    "(A:+1,B:-2.5e-3)", "(A:1:2,B)", "((A,B),C)", "A", "((A))", "(A)", "",
    ";", "(A,B); ;", "  ((A,B),C);;  ", "('N_asco_dipuas':0.1,'N_irid_inir22':0.2);",
    "('O''Brien':0.1,'c':0.2);", "('a,b':0.1,('c(d)':0.1,'e:f;g[h]':0.1):0.05);",
    "('Candidatus Something sp.':0.1,'A B':0.1);",
    "(NC_012920.1:0.1,(gi|12345|ref:0.1,Genus_species-3/x+y:0.1):0.05);",
    "(  A  :0.1,( B :0.1, C :0.1):0.05);", "[&U]('A_1':0.1,'B_2':0.1)[&comment]:0.0;",
    "('',B,C)", "('''',B)", "('a'''',B)", "(A:1e,B:1e+,C:1.5e-2x)", "(A:-,B:+.,C:.)",
    "(A:0x10,B:1_000)", "(A[unclosed,B)", "(A,B))", "((A,B)", "(,,)", "(A,,B)",
    "( A\u0085,B ,\x1cC\x1f)", "(﻿A,B)", "(é:1,ü:2,中文:3)",
    "(A:1e400,B:1e-400,C:4.9406564584124654e-324)",
    "(A:0.1000000000000000055511151231257827,B:2.5000000000000001)",
    "((A,B),(C,D),(E,(F,G,H)));", "(((((A,B),C),D),E),F);",
]

_LABEL_POOL = ["A", "taxon_1", "Genus species", "O'Brien", "a,b", "c(d)", "x:y", "q[1]",
               "é", "中", "  pad  ", "semi;colon", "tab\there", "-", "1.5", "e5", "+"]
_LENGTHS = ["0.1", "1e-3", "2E+1", ".5", "+1", "-0.25", "0", "1.", "3e", "7.0e-12",
            "0.30000000000000004", "123456789.123456789"]


def _quote(label: str) -> str:
    if any(c in "()[],:;' \t\n\r" for c in label):
        return "'" + label.replace("'", "''") + "'"
    return label


def _random_text(rng: random.Random, n_leaves: int) -> str:
    """A Newick text with polytomies, internal labels, comments and lengths in
    several forms."""
    nodes = [_quote(rng.choice(_LABEL_POOL) + f"{rng.randrange(1000)}") for _ in range(n_leaves)]
    while len(nodes) > 1:
        k = min(len(nodes), rng.choice([2, 2, 2, 3, 4]))
        picked = [nodes.pop(rng.randrange(len(nodes))) for _ in range(k)]
        inner = ",".join(p + (":" + rng.choice(_LENGTHS) if rng.random() < 0.8 else "")
                         + ("[&c]" if rng.random() < 0.05 else "") for p in picked)
        label = _quote(rng.choice(_LABEL_POOL)) if rng.random() < 0.1 else ""
        nodes.append(f"({inner}){label}")
    return nodes[0] + ";"


def _length(x: float):
    """A length as JSON holds it: null for NaN, a string for an infinity."""
    if math.isnan(x):
        return None
    return x if math.isfinite(x) else ("Infinity" if x > 0 else "-Infinity")


def _record(text: str) -> dict:
    """What tree_io.read_tree makes of text: every node's name, the links, the
    lengths (null for NaN, a string for an infinity), the leaf count and
    whether a polytomy was split; or the error it raises."""
    from hifuku.taxa import TaxonTable
    from hifuku.tree_io import read_tree
    try:
        tree = read_tree(text, TaxonTable(), from_string=True)
    except Exception as exc:  # the reader's refusal is part of its behavior
        return {"text": text, "error": type(exc).__name__}
    return {"text": text, "n_leaves": int(tree.n_leaves), "n_nodes": int(tree.n_nodes),
            "labels": list(tree.names), "parent": tree.parent.tolist(),
            "left_child": tree.left_child.tolist(), "right_child": tree.right_child.tolist(),
            "edge_len": [_length(x) for x in tree.edge_len.tolist()],
            "had_polytomy": bool(tree.had_multifurcations)}


def newick_fixture() -> dict:
    """tree_io.read_tree of the edge texts and of 100 random texts, and the
    code points that Python's str.strip removes."""
    rng = random.Random(2026)
    texts = list(_EDGE_TEXTS)
    texts += [_random_text(rng, rng.randrange(1, 30)) for _ in range(100)]
    whitespace = [cp for cp in range(sys.maxunicode + 1) if chr(cp).isspace()]
    return {"python_whitespace": whitespace, "cases": [_record(t) for t in texts]}


# -- FASTA --------------------------------------------------------------------

#: Texts at the edges of what DendroPy's FASTA reader accepts.
_FASTA_EDGES = [
    ">a\nACGT\n>b\nACGA\n>c\nAAAA\n",
    ">a\r\nACGT\r\n>b\r\nACGA\r\n>c\r\nAAAA\r\n",
    ">a\rACGT\r>b\rACGA\r>c\rAAAA\r",
    "\n\n>a \n AC GT \n\n>  b\t\nac\nga\n>c\nAAAA",
    ">a\nACGT\n>A\nACGT\n>c\nAAAA\n",
    ">a\nACGT\n>b\n>c\nAAAA\n",
    ">a\nACGT\n>b\nACGA\n>c\n",
    "ACGT\n>a\nACGT\n",
    "",
    "﻿>a\nACGT\n>b\nACGA\n>c\nAAAA\n",
    ">a\nACGTRYMKWSBDHVN-?X\n>b\nacgtrymkwsbdhvn-?X\n>c\nACGTACGTACGTACGTAC\n",
    ">a\nACGTx\n>b\nACGTA\n>c\nAAAAA\n",
    ">a\nACGTU\n>b\nACGTA\n>c\nAAAAA\n",
    ">a\nARNDCQEGHILKMFPSTWYV\n>b\narndcqeghilkmfpstwyv\n>c\nBZX*-?bzx*ARNDCQEGHI\n",
    ">a\nACDE\n>b\nACDO\n>c\nACDE\n",
    ">a\nACGT\n>b\nAC\n>c\nACGTAC\n",
    ">a\nMKV\n>b\nMK\n>c\nM\n",
    ">Σισυφος\nACGT\n>σισυφοσ\nACGT\n>c\nAAAA\n",
    ">İstanbul\nACGT\n>i̇stanbul\nACGT\n>c\nAAAA\n",
    ">Straße\nACGT\n>STRASSE\nACGT\n>c\nAAAA\n",
    ">é \nACGT\n> 中\nACGA\n>\x1cc\x1f\nAAAA\n",
    ">a\x0bb\nACGT\n>c\x0cd\nACGA\n>e\x85f\nAAAA\n",
    ">a\nAC GT\n>b\nAC GA\n>c\nAA\x1cAA\n",
    ">a b\nACGT\n>a  b\nACGT\n>c\nAAAA\n",
    ">a\nACGT\n>b\nACGA\n>c\nAAAA\n>d\nACGT\n>e\nACGT\n",
    ">a\n", ">a\n\n>b\nAC\n",
]


def _random_fasta(rng: random.Random) -> str:
    """An aligned or ragged FASTA text of DNA or protein, with ambiguity
    codes, case, line wrapping, blank lines and either line ending."""
    dna = rng.random() < 0.5
    alphabet = ("ACGT" * 6 + "acgtRYN-?") if dna else ("ARNDCQEGHILKMFPSTWYV" * 2 + "xBZ*-?")
    n_taxa, n_sites = rng.randrange(3, 12), rng.randrange(1, 120)
    newline = rng.choice(["\n", "\r\n"])
    lines = []
    for k in range(n_taxa):
        lines.append(f">t{k}_{rng.randrange(10**6)}" + rng.choice(["", " ", "\t"]))
        length = n_sites if rng.random() < 0.9 else rng.randrange(1, n_sites + 1)
        seq = "".join(rng.choice(alphabet) for _ in range(length))
        width = rng.choice([10, 60, 1000])
        lines += [seq[i:i + width] for i in range(0, len(seq), width)]
        if rng.random() < 0.1:
            lines.append("")
    return newline.join(lines) + newline


def _fasta_record(text: str, folder: Path) -> dict:
    """What alignment.load_alignment makes of a file that holds text in
    UTF-8: the sequence type, the labels, the patterns (one row per label)
    and the weights; or the error it raises."""
    from hifuku.alignment import load_alignment
    from hifuku.taxa import TaxonTable
    path = folder / "case.fasta"
    path.write_bytes(text.encode("utf-8"))
    try:
        aln = load_alignment(path, TaxonTable())
    except Exception as exc:  # the reader's refusal is part of its behavior
        return {"text": text, "error": type(exc).__name__}
    return {"text": text, "seq_type": aln.seq_type, "labels": list(aln.index.labels),
            "patterns": aln.patterns.tolist(), "weights": aln.weights.tolist(),
            "n_sites": int(aln.n_sites)}


def _alphabets() -> dict:
    """Each symbol of DendroPy's DNA and protein alphabets as hifuku.alignment
    reads them (with "x" in DNA), with the code that alignment's encoders
    give it."""
    import dendropy
    from hifuku.alignment import _aa_encoder, _dna_encoder
    out = {}
    for name, cls, encode in (("DNA", dendropy.DnaCharacterMatrix, _dna_encoder),
                              ("AA", dendropy.ProteinCharacterMatrix, _aa_encoder)):
        symbols = cls().default_state_alphabet.full_symbol_state_map
        out[name] = {s: encode(state) for s, state in symbols.items() if s is not None}
    return out


def fasta_fixture() -> dict:
    """alignment.load_alignment of the edge texts and of 60 random texts, and
    the symbols of DendroPy's two alphabets with their codes."""
    import tempfile
    rng = random.Random(2027)
    texts = list(_FASTA_EDGES) + [_random_fasta(rng) for _ in range(60)]
    with tempfile.TemporaryDirectory() as folder:
        cases = [_fasta_record(t, Path(folder)) for t in texts]
    return {"alphabets": _alphabets(), "cases": cases}


# -- neighbor joining ---------------------------------------------------------

def _random_alignment(rng: random.Random) -> str:
    """A DNA or protein alignment with identical rows, gaps, a row of gaps
    only, saturated pairs and labels in several scripts, one of them above
    U+FFFF."""
    dna = rng.random() < 0.6
    states = "ACGT" if dna else "ARNDCQEGHILKMFPSTWYV"
    n_taxa, n_sites = rng.randrange(3, 16), rng.randrange(5, 160)
    root = [rng.choice(states) for _ in range(n_sites)]
    rows = []
    for _ in range(n_taxa):
        rate = rng.choice([0.0, 0.02, 0.1, 0.3, 0.9])
        row = [rng.choice(states) if rng.random() < rate else c for c in root]
        rows.append(["-" if rng.random() < 0.05 else c for c in row])
    if rng.random() < 0.2:
        rows[rng.randrange(n_taxa)] = ["-"] * n_sites
    if rng.random() < 0.3:
        rows[1] = list(rows[0])
    names = [rng.choice(["t", "T", "é", "中", "\U0001d49c", "z"]) + str(k)
             for k in range(n_taxa)]
    rng.shuffle(names)
    return "".join(f">{name}\n{''.join(row)}\n" for name, row in zip(names, rows))


def _tree_record(tree) -> dict:
    return {"n_leaves": int(tree.n_leaves), "n_nodes": int(tree.n_nodes),
            "names": list(tree.names[:tree.n_leaves]), "parent": tree.parent.tolist(),
            "left_child": tree.left_child.tolist(), "right_child": tree.right_child.tolist(),
            "edge_len": [_length(x) for x in tree.edge_len.tolist()]}


def _nj_record(text: str, min_occupancy: float, folder: Path) -> dict:
    """nj.tree_distances and nj.nj_tree of the alignment that text holds,
    with the taxon table that loading it fills, as Framework.build does."""
    from hifuku.alignment import load_alignment
    from hifuku.nj import nj_tree, tree_distances
    from hifuku.taxa import TaxonTable
    path = folder / "case.fasta"
    path.write_bytes(text.encode("utf-8"))
    tt = TaxonTable()
    aln = load_alignment(path, tt)
    d, labels, _ = tree_distances(aln, min_occupancy=min_occupancy)
    out = {"text": text, "min_occupancy": min_occupancy, "labels": list(labels),
           "d": [[float(x) for x in row] for row in d]}
    try:
        tree = nj_tree(aln, tt, min_occupancy=min_occupancy)
    except Exception as exc:  # the refusal is part of the behavior
        out["error"] = type(exc).__name__
        return out
    out["tree"] = _tree_record(tree)
    return out


def _restrict_record(text: str, keep: list) -> dict:
    """HifukuTree.restrict of the tree that text holds, to the leaves keep."""
    from hifuku.taxa import TaxonTable
    from hifuku.tree_io import read_tree
    tree = read_tree(text, TaxonTable(), from_string=True)
    try:
        restricted = tree.restrict(keep)
    except Exception as exc:  # the refusal is part of the behavior
        return {"text": text, "keep": keep, "error": type(exc).__name__}
    return {"text": text, "keep": keep, **_tree_record(restricted)}


def nj_fixture() -> dict:
    """The distances and the neighbor-joining tree of 40 random alignments,
    each at two occupancy floors, the restrictions of 60 random trees, and
    the cap of the corrections."""
    import tempfile
    from hifuku.constants import _SATURATED_DIST
    from hifuku.taxa import TaxonTable
    from hifuku.tree_io import read_tree
    import warnings
    rng = random.Random(2028)
    texts = [_random_alignment(rng) for _ in range(40)]
    # Some alignments saturate on purpose, and nj_tree warns about them.
    with tempfile.TemporaryDirectory() as folder, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cases = [_nj_record(t, occ, Path(folder)) for t in texts for occ in (0.0, 0.6)]
    restrict = []
    for _ in range(60):
        text = _random_text(rng, rng.randrange(2, 25))
        leaves = read_tree(text, TaxonTable(), from_string=True).leaf_labels
        keep = sorted(set(rng.sample(leaves, rng.randrange(0, len(leaves) + 1))))
        restrict.append(_restrict_record(text, keep))
    return {"saturated_dist": float(_SATURATED_DIST), "cases": cases, "restrict": restrict}


# -- the branch-score metric --------------------------------------------------

def _random_binary(rng: random.Random, names: list, lengths=None) -> str:
    """A random rooted binary tree over names, as Newick with repr lengths;
    ``lengths`` draws each length (uniform on [0, 0.3] by default)."""
    draw = lengths or (lambda: rng.uniform(0.0, 0.3))
    nodes = [f"{name}:{draw()!r}" for name in names]
    while len(nodes) > 2:
        a = nodes.pop(rng.randrange(len(nodes)))
        b = nodes.pop(rng.randrange(len(nodes)))
        nodes.append(f"({a},{b}):{draw()!r}")
    return f"({nodes[0]},{nodes[1]});"


def _relength(rng: random.Random, text: str) -> str:
    """The same topology with every length drawn again."""
    import re
    return re.sub(r":[0-9.e+-]+", lambda _m: f":{rng.uniform(0.0, 0.3)!r}", text)


def metric_fixture() -> dict:
    """BranchScoreMetric of 60 pairs of trees, with the framework constants
    it reads: pairs over one taxon set, pairs that share at least
    METRIC_MIN_SHARED_TAXA taxa, pairs that share fewer, a tree against
    itself and against its own topology with other lengths."""
    from hifuku.constants import METRIC_MIN_SHARED_TAXA, METRIC_W
    from hifuku.metric.branch_score import BranchScoreMetric
    from hifuku.precision import anchor_snap
    from hifuku.taxa import TaxonTable
    from hifuku.tree_io import read_tree
    rng = random.Random(2029)
    pool = [f"t{k}" for k in range(70)]
    pairs = []
    for k in range(60):
        kind = k % 5
        if kind == 0:     # one taxon set
            names = rng.sample(pool, rng.randrange(4, 50))
            a, b = _random_binary(rng, names), _random_binary(rng, rng.sample(names, len(names)))
        elif kind == 1:   # overlapping sets, enough shared
            common = rng.sample(pool, rng.randrange(35, 50))
            rest = [n for n in pool if n not in common]
            a = _random_binary(rng, common + rng.sample(rest, rng.randrange(0, 8)))
            b = _random_binary(rng, common + rng.sample(rest, rng.randrange(1, 8)))
        elif kind == 2:   # overlapping sets, too few shared
            common = rng.sample(pool, rng.randrange(4, 34))
            rest = [n for n in pool if n not in common]
            a = _random_binary(rng, common + rest[:3])
            b = _random_binary(rng, common + rest[3:9])
        elif kind == 3:   # a tree against itself
            a = b = _random_binary(rng, rng.sample(pool, rng.randrange(4, 60)))
        else:             # one topology, other lengths
            a = _random_binary(rng, rng.sample(pool, rng.randrange(4, 60)))
            b = _relength(rng, a)
        pairs.append((a, b))
    tt = TaxonTable()
    trees = [(read_tree(a, tt, from_string=True), read_tree(b, tt, from_string=True)) for a, b in pairs]
    metric = BranchScoreMetric(w=METRIC_W)
    cases = []
    for (a, b), (t1, t2) in zip(pairs, trees):
        d, quality = metric(t1, t2)
        cases.append({"a": a, "b": b, "d": None if math.isnan(d) else d, "quality": quality,
                      "shared": BranchScoreMetric.shared_taxa(t1, t2)})
    c0, c1 = anchor_snap()
    return {"taxa": list(tt.labels), "w": METRIC_W, "snap": [c0, c1],
            "min_shared": METRIC_MIN_SHARED_TAXA, "cases": cases}


# -- tree space ---------------------------------------------------------------

def treespace_fixture() -> dict:
    """ordination.split_coordinates of clouds of trees on one taxon set, with
    fidelity.minimum_spanning_tree of the coordinates and fidelity.mst_extension
    of a map of them: clouds of random trees, of one topology with other
    lengths, and of a few topologies each drawn more than once."""
    from hifuku.constants import METRIC_W
    from hifuku.fidelity import minimum_spanning_tree, mst_extension
    from hifuku.metric.branch_score import BranchScoreMetric
    from hifuku.ordination import split_coordinates
    from hifuku.taxa import TaxonTable
    from hifuku.tree_io import read_tree
    rng = random.Random(2031)
    tt = TaxonTable()
    clouds = []
    for k, (n_taxa, n_trees) in enumerate([(5, 6), (12, 30), (16, 12), (8, 40)]):
        names = [f"s{j}" for j in range(n_taxa)]
        if k == 1:
            base = _random_binary(rng, names)
            texts = [_relength(rng, base) for _ in range(n_trees)]
        elif k == 3:
            bases = [_random_binary(rng, rng.sample(names, n_taxa)) for _ in range(4)]
            texts = [_relength(rng, rng.choice(bases)) for _ in range(n_trees)]
        else:
            texts = [_random_binary(rng, rng.sample(names, n_taxa)) for _ in range(n_trees)]
        clouds.append(texts)
    cases = []
    for texts in clouds:
        trees = [read_tree(t, tt, from_string=True) for t in texts]
        for w in (METRIC_W, 0.0, 1.0):
            V = split_coordinates(trees, BranchScoreMetric(w=w))
            # A map: the first two coordinates, with a fixed perturbation.
            xy = V[:, :2] + np.array([[math.sin(3 * i), math.cos(5 * i)] for i in range(len(V))]) * 0.01
            cases.append({"trees": texts, "w": w, "width": int(V.shape[1]),
                          "coords": [float(x) for x in V.ravel()],
                          "edges": [int(e) for e in minimum_spanning_tree(V).ravel()],
                          "xy": [float(x) for x in xy.ravel()],
                          "extension": mst_extension(V, xy)})
    return {"taxa": list(tt.labels), "cases": cases}


# -- substitution models ------------------------------------------------------

def models_fixture() -> dict:
    """The exchangeabilities and frequencies of each published model, as
    substitution's constructors give them, and cli._resolve_model of names
    and sequence types, with its refusals."""
    from hifuku.cli import _resolve_model
    from hifuku.substitution import jc69, jtt, lg, wag
    models = {name: {"exchangeabilities": [float(x) for x in m.exchangeabilities],
                     "freqs": [float(x) for x in m.given_freqs]}
              for name, m in (("jc69", jc69()), ("lg", lg()), ("wag", wag()), ("jtt", jtt()))}
    resolve = []
    for name in ("auto", "AUTO", "jc69", "LG", "wag", "Jtt", "gtr", "", "lg (auto)"):
        for seq_type in ("DNA", "AA", None):
            try:
                model, label = _resolve_model(name, seq_type)
            except ValueError:
                resolve.append({"name": name, "seq_type": seq_type, "error": True})
                continue
            resolve.append({"name": name, "seq_type": seq_type, "label": label,
                            "exchangeabilities": [float(x) for x in model.exchangeabilities],
                            "freqs": [float(x) for x in model.given_freqs]})
    return {"models": models, "resolve": resolve}


FIXTURES = {
    "newick.json": newick_fixture,
    "fasta.json": fasta_fixture,
    "nj.json": nj_fixture,
    "metric.json": metric_fixture,
    "treespace.json": treespace_fixture,
    "models.json": models_fixture,
}


def text_of(name: str) -> str:
    """The text of the fixture ``name``, with the reference's versions."""
    value = {"reference": _reference(), **FIXTURES[name]()}
    return json.dumps(value, indent=1, sort_keys=True, allow_nan=False) + "\n"


def main() -> None:
    TARGET.mkdir(parents=True, exist_ok=True)
    for name in FIXTURES:
        (TARGET / name).write_text(text_of(name))
    print(f"wrote {len(FIXTURES)} fixtures to {TARGET.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
