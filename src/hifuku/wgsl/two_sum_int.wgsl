// TwoSum with its error computed in integers.  a, b and s = fl(a + b) are
// decoded into sign, integer significand M below 2^24, and exponent E with
// x = M 2^E.  All three are integer multiples of 2^emin, the smallest of the
// three exponents, and the exact error a + b - s is below 2^31 such units,
// so a + b - s formed modulo 2^32 is exact.  WGSL integer arithmetic is
// exact, so the result does not depend on how a compiler treats
// floating-point expressions.  When the device rounds to nearest, the exact
// error of a rounded sum is itself a float32 value, so the residue converts
// to f32 without rounding.
// Domain: finite operands, each zero or at least FF_TWO_SUM_MIN (2^-103) in
// magnitude, because a device may flush subnormal values to zero.
// Ref: knuth1997seminumerical (section 4.2.2, Theorem B, p. 236).

// Sign, significand and exponent of x.  Zero gets exponent 1000, so that it
// never sets the smallest exponent.
fn ff_decode(x: f32) -> vec3<i32> {
    let bits = bitcast<u32>(x);
    let biased = i32((bits >> 23u) & 0xffu);
    let fraction = i32(bits & 0x7fffffu);
    var significand = fraction;
    var exponent = -149;
    if (biased != 0) { significand = fraction | 0x800000; exponent = biased - 150; }
    if (significand == 0) { exponent = 1000; }
    return vec3<i32>(select(1, -1, (bits >> 31u) == 1u), significand, exponent);
}

// The decoded value in units of 2^emin, modulo 2^32, as wrapping u32.
fn ff_aligned(d: vec3<i32>, emin: i32) -> u32 {
    if (d.y == 0) { return 0u; }
    let shift = d.z - emin;
    var units = 0u;
    if (shift < 32) { units = u32(d.y) << u32(shift); }
    if (d.x < 0) { units = 0u - units; }
    return units;
}

fn ff_two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = a + b;
    let da = ff_decode(a);
    let db = ff_decode(b);
    if (da.y == 0) { return vec2<f32>(b, 0.0); }
    if (db.y == 0) { return vec2<f32>(a, 0.0); }
    // Exponents more than 26 apart: the smaller operand is below half a unit
    // in the last place of the larger, so the sum is the larger operand and
    // the error is the smaller.
    if (da.z - db.z > 26) { return vec2<f32>(a, b); }
    if (db.z - da.z > 26) { return vec2<f32>(b, a); }
    let ds = ff_decode(s);
    let emin = min(min(da.z, db.z), ds.z);
    let units = bitcast<i32>(ff_aligned(da, emin) + ff_aligned(db, emin) - ff_aligned(ds, emin));
    return vec2<f32>(s, ldexp(f32(units), emin));
}
