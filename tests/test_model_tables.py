"""The published model tables hold the values of their source files.

The tables of hifuku.substitution were compared, entry by entry, with the
PAML-format files the models are distributed as: wag.dat (PAML's copy and
the copy that Whelan and Goldman prepared, September 2000), lg.dat (Le and
Gascuel 2008) and jones.dat (Jones, Taylor and Thornton 1992).  WAG's
cysteine row had four entries out of place, one of them LG's value; this
pins the row as wag.dat gives it.
"""
from hifuku import substitution

AA = "ARNDCQEGHILKMFPSTWYV"

#: Cysteine's exchangeabilities in WAG, C-Q to C-V, from wag.dat.
WAG_CYSTEINE = (0.0988179, 0.021352, 0.306674, 0.248972, 0.170135, 0.384287,
                0.0740339, 0.390482, 0.398020, 0.109404, 1.407660, 0.512984,
                0.717070, 0.543833, 1.002140)


def _row(table, i):
    """The entries r_ij, j > i, of an upper triangle held by rows."""
    start = sum(19 - k for k in range(i))
    return table[start:start + 19 - i]


def test_the_tables_hold_190_exchangeabilities_and_20_frequencies():
    for exch, freqs in ((substitution._LG_EXCH, substitution._LG_FREQS),
                        (substitution._WAG_EXCH, substitution._WAG_FREQS)):
        assert len(exch) == 190 and len(freqs) == 20
    assert len(substitution._JTT_LOWER) == 190 and len(substitution._JTT_FREQS) == 20


def test_wag_cysteine_row_is_wag_dat():
    assert _row(substitution._WAG_EXCH, AA.index("C")) == WAG_CYSTEINE


def test_wag_and_lg_differ_at_cysteine_threonine():
    """The two matrices were estimated apart; the entry that WAG had copied
    from LG is WAG's own again."""
    c, t = AA.index("C"), AA.index("T")
    wag = _row(substitution._WAG_EXCH, c)[t - c - 1]
    lg = _row(substitution._LG_EXCH, c)[t - c - 1]
    assert (wag, lg) == (0.512984, 1.143480)
