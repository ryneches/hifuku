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


FIXTURES = {
    "newick.json": newick_fixture,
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
