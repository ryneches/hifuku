"""
Alignment I/O and site-pattern compression.

Reads FASTA/PHYLIP alignments into integer-encoded site patterns with
per-pattern multiplicities.  Handles DNA and amino-acid alignments.

State encoding
--------------
DNA: 4-bit tip-partial encoding, the bit-code scheme that libpll uses for
nucleotides:
  A=1, C=2, G=4, T=8; ambiguities = bitwise OR of component bits;
  gap/N = 15 (all states).  This encoding flows directly into the
  Felsenstein pruning recursion: tip partial[s] = 1 iff
  bit s is set.

Amino acids: 0-based index into standard 20-state alphabet:
  A=0, R=1, N=2, D=3, C=4, Q=5, E=6, G=7, H=8, I=9, L=10, K=11,
  M=12, F=13, P=14, S=15, T=16, W=17, Y=18, V=19; X/gap/ambiguous = 20.

- Concept from: libpll-2 9be0d0a, src/maps.c, pll_map_nt.  The scheme is the
  assignment of one bit per base, with an ambiguity code as the OR of its bases
  and gap, N and ? as all four bits.  The table here is Hifuku's own.
- Ref: sukumaran2010dendropy (DendroPy CharacterMatrix API).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Union

import numpy as np
import dendropy

from hifuku.taxa import TaxonTable, AlignmentIndex


def _accept_lower_case_x() -> None:
    """Make DendroPy's DNA alphabet read "x" as "N", as it reads "X".

    The alphabet is case-insensitive, and it accepts every symbol in either
    case except the synonym "X" of "N": DendroPy 5.0.8 adds the other case
    of each state symbol but not of a synonym.  A DNA alignment with a
    lower-case "x" then fails as DNA, and ``load_alignment`` reads it as
    protein, since A, C, G and T are amino-acid symbols too.  This adds the
    synonym that the upstream fix defines, and does nothing on a DendroPy
    that defines it already.

    Remove this function and its call once the DendroPy that env.lock pins
    holds the fix: https://github.com/jeetsukumaran/DendroPy/pull/274
    ("Accept symbol synonyms in either case in case-insensitive alphabets").
    """
    alphabet = dendropy.DNA_STATE_ALPHABET
    if "x" not in alphabet.full_symbol_state_map:
        alphabet.new_symbol_synonym("x", "N")


_accept_lower_case_x()

# ---------------------------------------------------------------------------
# DNA encoding  (concept from libpll-2 9be0d0a, src/maps.c, pll_map_nt)

_DNA_BITS: dict[str, int] = {"A": 1, "C": 2, "G": 4, "T": 8}
_DNA_GAP_CODE: int = 15  # gap / N: all states

def _dna_code(fundamental_symbols: set[str]) -> int:
    """Map a set of fundamental DNA symbols to a 4-bit integer code."""
    bits = 0
    for s in fundamental_symbols:
        bits |= _DNA_BITS.get(s, _DNA_GAP_CODE)
    return bits if bits else _DNA_GAP_CODE


# ---------------------------------------------------------------------------
# Amino-acid encoding

_AA_ORDER = "ARNDCQEGHILKMFPSTWYV"
_AA_ENCODE: dict[str, int] = {a: i for i, a in enumerate(_AA_ORDER)}
_AA_AMBIG_CODE: int = 20  # X, B, Z, gap


def _aa_code(fundamental_symbols: set[str]) -> int:
    """Map a set of fundamental AA symbols to a 0-based integer code."""
    if len(fundamental_symbols) == 1:
        sym = next(iter(fundamental_symbols))
        return _AA_ENCODE.get(sym, _AA_AMBIG_CODE)
    return _AA_AMBIG_CODE  # any ambiguity maps to the "all-states" code


# ---------------------------------------------------------------------------
# Public data structures

@dataclass(frozen=True)
class Alignment:
    """
    Compressed alignment with site-pattern multiplicities.

    Attributes
    ----------
    seq_type : 'DNA' or 'AA'
    index    : AlignmentIndex tying local taxa to the global TaxonTable
    patterns : uint8 array of shape (n_local, n_patterns) - encoded states
    weights  : int32 array of shape (n_patterns,) - column multiplicities
    n_sites  : total alignment length (= weights.sum())
    """
    seq_type: str
    index: AlignmentIndex
    patterns: np.ndarray
    weights: np.ndarray
    n_sites: int

    def __repr__(self) -> str:
        return (
            f"Alignment(seq_type={self.seq_type!r}, "
            f"n_taxa={self.index.n_local}, "
            f"n_patterns={self.patterns.shape[1]}, "
            f"n_sites={self.n_sites})"
        )


# ---------------------------------------------------------------------------
# Loader

def load_alignment(
    path: Union[str, Path],
    taxon_table: TaxonTable,
    *,
    schema: str = "fasta",
) -> Alignment:
    """
    Read an alignment file and return a compressed :class:`Alignment`.

    Parameters
    ----------
    path        : FASTA or PHYLIP file path.
    taxon_table : Shared global TaxonTable; taxa are registered here.
    schema      : ``'fasta'`` (default) or ``'phylip'``.

    Notes
    -----
    Sequence type (DNA vs protein) is inferred from the DendroPy matrix
    class that successfully parses the file.

    - Ref: sukumaran2010dendropy (CharacterMatrix API; taxon registration).
    """
    # Try DNA first, fall back to protein
    # Ref: sukumaran2010dendropy (CharacterMatrix API)
    cm, seq_type = _read_character_matrix(Path(path), schema.lower())
    return _from_matrix(cm, seq_type, taxon_table)


def alignment_from_text(
    text: str,
    taxon_table: TaxonTable,
    *,
    schema: str = "fasta",
) -> Alignment:
    """
    Read an alignment from the text of a file, as :func:`load_alignment` reads
    the file.

    A survey file holds the bytes of each alignment it read, and this reads
    them without writing them to a file first.

    A file opened in text mode ends lines at "\\n", "\\r\\n" and "\\r", but
    DendroPy 5.0.8 reads text given as a string with lines that end at "\\n"
    only.  The text is therefore given "\\n" line endings first, so that it
    reads as the file that held it.  The replacement can go once the
    DendroPy that env.lock pins holds the upstream fix:
    https://github.com/jeetsukumaran/DendroPy/pull/273 ("Read string and URL
    sources with the line endings of a file").

    Parameters
    ----------
    text        : The FASTA or PHYLIP text.
    taxon_table : Shared global TaxonTable; taxa are registered here.
    schema      : ``'fasta'`` (default) or ``'phylip'``.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    cm, seq_type = _read_character_matrix(None, schema.lower(), data=text)
    return _from_matrix(cm, seq_type, taxon_table)


def _from_matrix(cm, seq_type: str, taxon_table: TaxonTable) -> Alignment:
    labels = [t.label.strip() for t in cm.taxon_namespace]
    index = AlignmentIndex(taxon_table, labels)

    # Encode each sequence to a list of integer codes
    encoder = _dna_encoder if seq_type == "DNA" else _aa_encoder
    encoded_cols = _encode_matrix(cm, labels, encoder)  # list[tuple[int,...]]

    patterns, weights = _compress_patterns(encoded_cols, len(labels))

    return Alignment(
        seq_type=seq_type,
        index=index,
        patterns=patterns,
        weights=weights,
        n_sites=int(weights.sum()),
    )


def peek_seq_type(path: str | Path, *, schema: str = "fasta") -> str:
    """Return ``'DNA'`` or ``'AA'`` without building a TaxonTable or encoding patterns."""
    _, seq_type = _read_character_matrix(Path(path), schema.lower())
    return seq_type


# ---------------------------------------------------------------------------
# Internal helpers

def _read_character_matrix(
    path: Path | None, schema: str, *, data: str | None = None
) -> tuple[dendropy.CharacterMatrix, str]:
    """Return (CharacterMatrix, seq_type_str) from a file, or from ``data``,
    the text of one.  Tries DNA first."""
    # Ref: sukumaran2010dendropy
    source = {"data": data} if data is not None else {"path": str(path)}
    try:
        cm = dendropy.DnaCharacterMatrix.get(schema=schema, **source)
        return cm, "DNA"
    except Exception:
        pass
    try:
        cm = dendropy.ProteinCharacterMatrix.get(schema=schema, **source)
        return cm, "AA"
    except Exception as exc:
        where = path if data is None else "the alignment text"
        raise ValueError(
            f"Cannot parse {where} as DNA or protein alignment ({schema!r}): {exc}"
        ) from exc


def _dna_encoder(state: "dendropy.datamodel.charstatemodel.StateIdentity") -> int:
    """Encode a DendroPy DNA StateIdentity to a 4-bit integer."""
    fund = state.fundamental_symbols  # set of single-char base strings
    if fund is None or not fund:
        return _DNA_GAP_CODE
    return _dna_code(set(fund))


def _aa_encoder(state: "dendropy.datamodel.charstatemodel.StateIdentity") -> int:
    """Encode a DendroPy protein StateIdentity to a 0-based integer."""
    fund = state.fundamental_symbols
    if fund is None or not fund:
        return _AA_AMBIG_CODE
    return _aa_code(set(fund))


def _encode_matrix(
    cm: dendropy.CharacterMatrix,
    labels: list[str],
    encoder,
) -> list[tuple[int, ...]]:
    """
    Return a list of columns, each column is a tuple of int codes
    in the same order as *labels*.
    """
    n_taxa = len(labels)
    label_to_row = {lbl: cm[cm.taxon_namespace.get_taxon(lbl)] for lbl in labels}

    n_cols = max(len(seq) for seq in label_to_row.values())
    columns: list[tuple[int, ...]] = []
    for col_idx in range(n_cols):
        col = tuple(
            encoder(label_to_row[lbl][col_idx])
            if col_idx < len(label_to_row[lbl])
            else (_DNA_GAP_CODE if encoder is _dna_encoder else _AA_AMBIG_CODE)
            for lbl in labels
        )
        columns.append(col)

    return columns


def _compress_patterns(
    columns: list[tuple[int, ...]], n_taxa: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    Collapse identical site columns.

    Returns
    -------
    patterns : uint8 array (n_taxa, n_unique_patterns)
    weights  : int32 array (n_unique_patterns,) - column multiplicity
    """
    counts: dict[tuple[int, ...], int] = {}
    order: list[tuple[int, ...]] = []
    for col in columns:
        if col not in counts:
            counts[col] = 0
            order.append(col)
        counts[col] += 1

    n_patterns = len(order)
    patterns = np.empty((n_taxa, n_patterns), dtype=np.uint8)
    weights = np.empty(n_patterns, dtype=np.int32)

    for j, col in enumerate(order):
        for i, code in enumerate(col):
            patterns[i, j] = code
        weights[j] = counts[col]

    return patterns, weights
