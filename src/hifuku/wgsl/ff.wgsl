// Float-float (double-word) arithmetic: a value is the unevaluated sum of two
// f32, a high part and a low part below half a unit in its last place.
// ff_add is AccurateDWPlusDW, ff_mul is DWTimesDW1, and ff_mul_f is
// DWTimesFP2; their error bounds are in hifuku.constants.
// Ref: joldes2017tight (Algorithms 6, 8 and 10); muller2022formalization.

fn ff_add(x: vec2<f32>, y: vec2<f32>) -> vec2<f32> {
    let s = ff_two_sum(x.x, y.x);
    let t = ff_two_sum(x.y, y.y);
    let u = ff_two_sum(s.x, s.y + t.x);
    return ff_two_sum(u.x, u.y + t.y);
}

fn ff_mul(x: vec2<f32>, y: vec2<f32>) -> vec2<f32> {
    let p = ff_two_prod(x.x, y.x);
    return ff_two_sum(p.x, p.y + (x.x * y.y + x.y * y.x));
}

fn ff_mul_f(x: vec2<f32>, b: f32) -> vec2<f32> {
    let p = ff_two_prod(x.x, b);
    return ff_two_sum(p.x, p.y + x.y * b);
}

// A product kept as a high part in [0.5, 1), its low part, and an exponent:
// the value is (m.x + m.y) 2^e.  Scaling by a power of two is exact, so the
// exponent carries the magnitude without rounding.
fn ff_renorm(m: vec2<f32>, e: f32) -> vec4<f32> {
    let parts = frexp(m.x);
    return vec4<f32>(parts.fract, ldexp(m.y, -parts.exp), e + f32(parts.exp), 0.0);
}
