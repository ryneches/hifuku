// TwoProduct: p = fl(a b) and its exact error, p + e = a b, from one fused
// multiply-add.  Exact only on a device that fuses fma; the host checks with
// fused_fma() before it uses this form.
// Domain: normal factors with |a b| at or above FF_TWO_PROD_MIN (2^-79).
fn ff_two_prod(a: f32, b: f32) -> vec2<f32> {
    let p = a * b;
    return vec2<f32>(p, fma(a, b, -p));
}
