// The exponent limit of a walker's likelihood product.  hifuku.wgsl.walker
// puts the constant EXPONENT_LIMIT (i32) before this source.

// True when e lies outside [-EXPONENT_LIMIT, EXPONENT_LIMIT].  The two
// comparisons cover the most negative i32, whose abs() is itself.
fn past_limit(e: i32) -> bool {
    return e < -EXPONENT_LIMIT || e > EXPONENT_LIMIT;
}
