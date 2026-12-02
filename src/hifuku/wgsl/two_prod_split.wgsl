// TwoProduct by splitting: each factor is cut into a high part, the top 12
// bits of its significand taken by masking, and an exact low part.  Each of
// the four partial products then has at most 24 bits and is exact, and
// ff_two_sum adds them.  The result needs no fma.  Dekker rounds the head to
// nearest; masking truncates it, so the low part has the sign of the factor,
// and the count of bits in each partial product is the same.
// Domain: normal factors with |a b| at or above FF_TWO_PROD_MIN (2^-79).
// Ref: dekker1971floating (formulas 5.5 to 5.8, p. 232).
fn ff_split(a: f32) -> vec2<f32> {
    let high = bitcast<f32>(bitcast<u32>(a) & 0xfffff000u);
    return vec2<f32>(high, a - high);
}

fn ff_two_prod(a: f32, b: f32) -> vec2<f32> {
    let p = a * b;
    let x = ff_split(a);
    let y = ff_split(b);
    var e = ff_two_sum(x.x * y.x, -p);
    let t1 = ff_two_sum(e.x, x.x * y.y);
    e = vec2<f32>(t1.x, e.y + t1.y);
    let t2 = ff_two_sum(e.x, x.y * y.x);
    e = vec2<f32>(t2.x, e.y + t2.y);
    return vec2<f32>(p, (e.x + e.y) + x.y * y.y);
}
