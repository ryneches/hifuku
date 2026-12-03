// The exponent limit and the fitness of a walker's likelihood product.
// hifuku.wgsl.walker.fitness_source puts a float-float library and the
// constants EXPONENT_LIMIT (i32) and LN2 (float-float) before this source.
// The bound is in
// docs/theory/algebra/joldes2017tight-higham2002accuracy-walker-fitness.py.
// Ref: w3c2026wgsl (section 15.7.4.1, log).

// True when e lies outside [-EXPONENT_LIMIT, EXPONENT_LIMIT].  The two
// comparisons cover the most negative i32, whose abs() is itself.
fn past_limit(e: i32) -> bool {
    return e < -EXPONENT_LIMIT || e > EXPONENT_LIMIT;
}

// fl32(log(h) + e ln 2) for h in [1/2, 1) and |e| <= EXPONENT_LIMIT.  e is
// split into a multiple of 2^12 and a remainder in [0, 2^12), which float32
// holds exactly, so each product with ln 2 is a float-float product by an
// exact factor.
fn fitness_of(h: f32, e: i32) -> f32 {
    let e_hi = (e >> 12u) << 12u;
    let e_lo = e - e_hi;
    let scale = ff_add(ff_mul_f(LN2, f32(e_hi)), ff_mul_f(LN2, f32(e_lo)));
    return ff_add(vec2<f32>(log(h), 0.0), scale).x;
}
