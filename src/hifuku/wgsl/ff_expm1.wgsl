// The float-float expm1 of x <= 0.5, for the transition matrices of the WGSL
// survey engine.  hifuku.wgsl.library.expm1_source puts before this file the
// float-float library, the constants FF_EXPM1_FLOOR, LN2 and INV_LN2, and
// ff_expm1_taylor, the Horner chain of the Taylor series, unrolled.
// The algorithm and its bound are in
// docs/theory/algebra/joldes2017tight-higham2002accuracy-expm1.py.

fn ff_expm1(x: vec2<f32>) -> vec2<f32> {
    if (x.x <= FF_EXPM1_FLOOR) { return vec2<f32>(-1.0, 0.0); }
    // x = k ln 2 + r, with |r| about ln 2 / 2 at most.
    let k = round(x.x * INV_LN2);
    if (k == 0.0) { return ff_expm1_taylor(x); }
    let r = ff_add(x, ff_mul_f(-LN2, k));
    let e = ff_expm1_taylor(r);
    // expm1(x) = 2^k e + (2^k - 1); both parts of e scale exactly, and
    // 2^k - 1 is the exact pair that TwoSum gives.
    let ki = i32(k);
    let scaled = vec2<f32>(ldexp(e.x, ki), ldexp(e.y, ki));
    return ff_add(scaled, ff_two_sum(ldexp(1.0, ki), -1.0));
}
