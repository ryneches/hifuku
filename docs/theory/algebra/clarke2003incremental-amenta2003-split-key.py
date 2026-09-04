"""Verify the combining rule that builds a split key from its leaves.

A split key stands for the set of taxa below an edge.  It is built by combining
the values of those leaves one at a time, so a post-order pass fills a whole
tree in linear time.  That makes it an incremental multiset hash in the sense of
clarke2003incremental Definition 1, which asks for H(M union M') = H(M) + H(M'),
and it is the recursion Amenta et al. state as their Fact 1,
h(B) = h(B_L) + h(B_R), for disjoint child clades B_L and B_R.

The question this script settles is which combining operation to use.  The two
candidates are exclusive-or (Clarke's MSet-XOR-Hash, Corollary 1) and addition
modulo 2**64 (their MSet-Add-Hash, Corollary 2).  Clarke et al. write that "the
main difference between the MSet-XOR-Hash and MSet-Add-Hash is binary addition
without and with carry respectively", and that this is what separates set
collision resistance from multiset collision resistance.

Checked here, over the 64-bit words the implementation actually uses:

1. Exclusive-or is linear over GF(2).  Combining is then a GF(2) vector sum, so
   the key of a clade is a linear function of its indicator vector.
2. Linearity forces collisions by counting alone.  Any 65 values in GF(2)**64
   are linearly dependent, so some nonempty set of leaves combines to zero.
   Adding that set to any clade disjoint from it gives a different clade with
   the same key.  This is constructive and needs no unlucky draw.
3. Addition modulo 2**64 is not linear over GF(2).  Carry breaks the
   superposition that step 1 relies on, so the argument of step 2 does not run.
4. The complement rule is an involution under subtraction modulo 2**64, and the
   two sides of a split reach each other's complement.  Canonicalizing a split
   as min(value, complement) needs both.
5. Order independence.  Addition modulo 2**64 is associative and commutative, so
   a clade's key does not depend on the traversal that built it.

What this script does not claim.  Clarke et al.'s corollaries are about keyed
constructions: H_K is drawn from a pseudorandom family and a random nonce r is
mixed in, and their bounds are against an adversary who chooses inputs.  The
implementation uses a fixed public finalizer and no nonce, so it takes the
algebraic structure verified here and not the proven bound.  The inputs are tree
topologies rather than an adversary's choices, so the structure is what matters.
Amenta et al. meet the same risk differently: two independent hash functions, a
stored cardinality, and a checking pass that restarts with new random parameters
when a double collision is found.

Ref: clarke2003incremental (Definition 1; Corollary 1, MSet-XOR-Hash, and the
     paragraph following it on fixed r; Corollary 2, MSet-Add-Hash).
Ref: amenta2003linear-time (Fact 1, the recursive hash over disjoint children).
Implements tree_io.py (leaf_value, combine_leaf_values, complement_value) and
its device mirrors in chain_tree.py.
"""
import itertools

import sympy as sp
from sympy import GF, Matrix
from sympy.polys.matrices import DomainMatrix

WORD = 64
MASK = (1 << WORD) - 1


def _bits(value):
    """A 64-bit word as a GF(2) column vector, low bit first."""
    return [(value >> i) & 1 for i in range(WORD)]


def _leaf_value(index):
    """The SplitMix64 finalizer, as tree_io.leaf_value computes it."""
    z = (int(index) + 0x9E3779B97F4A7C15) & MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return (z ^ (z >> 31)) & MASK


def _check(name, expr):
    simplified = sp.simplify(expr)
    assert simplified == 0, f"{name}: expected 0, got {simplified}"
    print(f"  PASS  {name}")


# ---------------------------------------------------------------------------
# 1. Exclusive-or is addition in GF(2), bit by bit, with no carry between bits.
print("1. exclusive-or is GF(2) addition; addition modulo 2**64 is not")

x, y = sp.symbols("x y")
# Over GF(2) the sum of two bits is their exclusive-or.  Symbolically, on the
# idempotent domain {0, 1}, x + y - 2 x y is the exclusive-or of x and y.
for bx, by in itertools.product((0, 1), repeat=2):
    _check(f"xor({bx},{by}) is GF(2) sum",
           (bx + by - 2 * bx * by) - ((bx + by) % 2))

# Linearity of exclusive-or over GF(2): combining is a vector sum, so the key of
# a union of disjoint clades is the sum of their keys, in every bit at once.
va, vb, vc = _leaf_value(3), _leaf_value(11), _leaf_value(29)
lhs = Matrix(_bits(va ^ vb ^ vc))
rhs = (Matrix(_bits(va)) + Matrix(_bits(vb)) + Matrix(_bits(vc))).applyfunc(
    lambda e: e % 2)
_check("xor of three leaves is their GF(2) vector sum", (lhs - rhs).norm())

# Addition modulo 2**64 does not agree with the GF(2) sum wherever a carry runs.
# One explicit witness is enough to deny linearity.
carry_a, carry_b = 0b0011, 0b0001
assert (carry_a + carry_b) & MASK != carry_a ^ carry_b
print("  PASS  addition modulo 2**64 differs from xor once a carry runs "
      f"({carry_a:#06b} + {carry_b:#06b} = {(carry_a + carry_b):#06b}, "
      f"xor = {carry_a ^ carry_b:#06b})")


# ---------------------------------------------------------------------------
# 2. Linearity forces collisions by counting alone.
print("2. any 65 values in GF(2)**64 are dependent, so a zero set exists")

# The rank of any 64 x 65 matrix over GF(2) is at most 64, so its kernel is
# nontrivial.  Working in the GF(2) domain rather than over symbolic integers
# keeps the elimination in the field where the argument lives.
n_vectors = WORD + 1
columns = [_bits(_leaf_value(i)) for i in range(n_vectors)]
M = DomainMatrix(
    [[GF(2)(columns[c][r]) for c in range(n_vectors)] for r in range(WORD)],
    (WORD, n_vectors),
    GF(2),
)
rank = M.rref()[0].to_Matrix().rank()
assert rank <= WORD, f"rank {rank} exceeds the word width {WORD}"
assert rank < n_vectors, f"rank {rank} leaves no kernel among {n_vectors}"
print(f"  PASS  {n_vectors} vectors in a {WORD}-bit space have rank {rank}, "
      f"so the kernel is nontrivial")

# Exhibit an actual zero-combining set, by Gaussian elimination over GF(2) on
# concrete leaf values.  Each row tracks which leaves went into it.
rows = [(_leaf_value(i), frozenset([i])) for i in range(n_vectors)]
pivots = {}
zero_set = None
for value, members in rows:
    v, m = value, members
    while v:
        top = v.bit_length() - 1
        if top not in pivots:
            pivots[top] = (v, m)
            break
        pv, pm = pivots[top]
        v ^= pv
        m = m.symmetric_difference(pm)
    else:
        zero_set = m
        break

assert zero_set, "no dependency found among 65 leaf values"
combined = 0
for leaf in zero_set:
    combined ^= _leaf_value(leaf)
assert combined == 0, f"the exhibited set combines to {combined:#x}, not zero"
print(f"  PASS  {len(zero_set)} leaves combine under xor to exactly zero")

# Adding that set to a disjoint clade gives a different clade with the same key.
base = frozenset(range(n_vectors, n_vectors + 5))
assert not (base & zero_set), "the witness must be disjoint from the base clade"
grown = base | zero_set


def _xor_key(clade):
    out = 0
    for leaf in clade:
        out ^= _leaf_value(leaf)
    return out


assert base != grown
_check("two distinct clades share an xor key", _xor_key(base) - _xor_key(grown))


# ---------------------------------------------------------------------------
# 3. The same construction does not run under addition modulo 2**64.
print("3. the zero set of step 2 is not a zero set under addition")


def _add_key(clade):
    out = 0
    for leaf in clade:
        out = (out + _leaf_value(leaf)) & MASK
    return out


assert _add_key(base) != _add_key(grown), (
    "the xor witness must not also collide under addition")
print("  PASS  the same two clades take different keys under addition "
      f"({_add_key(base):#018x} against {_add_key(grown):#018x})")

# Carry couples the bits, so a set summing to zero modulo 2**64 cannot be read
# off a rank.  This is a statement about what the step 2 argument cannot reach,
# not a proof that no such set exists, so it is recorded as a note rather than
# asserted as a check.
print("  NOTE  step 2 counts dimensions, which addition modulo 2**64 does not "
      "offer; this denies the construction, not every collision")


# ---------------------------------------------------------------------------
# 4. The complement rule, as splits.py canonicalizes a split.
print("4. the complement is an involution and swaps the sides of a split")


def _complement(full, part):
    return (full - part) & MASK


full_20 = _add_key(frozenset(range(20)))
left = _add_key(frozenset(range(7)))
right = _add_key(frozenset(range(7, 20)))

_check("complement of the complement is the clade",
       _complement(full_20, _complement(full_20, left)) - left)
_check("the complement of one side is the other side",
       _complement(full_20, left) - right)
_check("the two sides combine to the whole taxon set",
       ((left + right) & MASK) - full_20)

# The canonical key is the smaller of the two sides, so both sides of one split
# reach one key.
assert min(left, _complement(full_20, left)) == min(
    right, _complement(full_20, right))
print("  PASS  both sides of a split canonicalize to one key")


# ---------------------------------------------------------------------------
# 5. Order independence, which a clade needs because it is a set.
print("5. a clade's key does not depend on the traversal that built it")

a, b, c = sp.symbols("a b c", integer=True, nonnegative=True)
_check("addition modulo 2**64 is associative",
       sp.Mod(sp.Mod(a + b, 2**WORD) + c, 2**WORD)
       - sp.Mod(a + sp.Mod(b + c, 2**WORD), 2**WORD))
_check("addition modulo 2**64 is commutative",
       sp.Mod(a + b, 2**WORD) - sp.Mod(b + a, 2**WORD))

leaves = [17, 3, 40, 8, 25, 1]
forward = _add_key(frozenset(leaves))
backward = 0
for leaf in reversed(leaves):
    backward = (backward + _leaf_value(leaf)) & MASK
_check("a permuted traversal reaches the same key", forward - backward)

# The empty clade is the identity, which is what a leaf outside the shared taxa
# contributes to a masked sweep.
_check("the empty clade is the identity", _add_key(frozenset()) - 0)

print("\nAll checks passed.")
