// The float-float reciprocal square root of x in [2^-60, 2^100], for the
// chart placement of the WGSL survey engine.  hifuku.wgsl.library.rsqrt_source
// puts the float-float library and the constant FF_RSQRT_NEWTON_STEPS before
// this file.  The algorithm and its bound are in
// docs/theory/algebra/w3c2026wgsl-joldes2017tight-ff-rsqrt.py.
// Ref: w3c2026wgsl (section 15.7.4.1, inverseSqrt and ldexp).

fn ff_rsqrt(x: vec2<f32>) -> vec2<f32> {
    // x = m 4^k with m_hi in [1/2, 2); the scaling by ldexp is exact.
    let k = frexp(x.x).exp >> 1u;
    let m = vec2<f32>(ldexp(x.x, -2 * k), ldexp(x.y, -2 * k));
    var y = vec2<f32>(inverseSqrt(m.x), 0.0);
    // Newton's method for 1 / y^2 - m: y <- y + y (1 - m y^2) / 2.
    for (var step = 0u; step < FF_RSQRT_NEWTON_STEPS; step = step + 1u) {
        let d = ff_add(vec2<f32>(1.0, 0.0), -ff_mul(m, ff_mul(y, y)));
        y = ff_add(y, ff_mul_f(ff_mul(y, d), 0.5));
    }
    return vec2<f32>(ldexp(y.x, -k), ldexp(y.y, -k));
}
