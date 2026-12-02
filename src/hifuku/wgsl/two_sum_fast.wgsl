// FastTwoSum: s = fl(a + b) and its exact error, s + e = a + b.  The operands
// are ordered by magnitude with a branch, and every intermediate passes
// through ff_opaque, so no two operations can be regrouped.  A select in
// place of the branch makes FXC, the Direct3D shader compiler, fail when a
// negated operand reaches it.  The result does not depend on the
// tie-breaking rule of rounding to nearest.
// Domain: finite operands, each zero or at least FF_TWO_SUM_MIN (2^-103) in
// magnitude, because a device may flush subnormal values to zero.
// Ref: knuth1997seminumerical (section 4.2.2, Theorem C, p. 236);
// dekker1971floating (Theorem 4.7, p. 228).
fn ff_two_sum(a: f32, b: f32) -> vec2<f32> {
    var x = b;
    var y = a;
    if (abs(a) >= abs(b)) { x = a; y = b; }
    let s = ff_opaque(x + y);
    let z = ff_opaque(s - x);
    return vec2<f32>(s, ff_opaque(y - z));
}
