// The walk's normal draw and scale factor, from uniforms the generator draws
// as the CUDA walk does.  hifuku.wgsl.moves.draws_source puts before this file
// the float-float library with ff_expm1 and the constants BOX_MULLER_FLOOR,
// TWO_PI and PI_BELOW (f32) and SCALE_WIDTH (float-float).  The bounds against
// the CUDA walk are in
// docs/theory/algebra/w3c2026wgsl-higham2002accuracy-walk-draws.py.
// Ref: w3c2026wgsl (section 15.7.4.1).

// A Normal(0, 1) draw by Box-Muller, as _normal_float, in float32.  The angle
// 2 pi u2 is reduced to 2 pi (u2 - 1/2), with cos(2 pi u2) = -cos(2 pi (u2 - 1/2)),
// and held within [-pi, pi], where the specification states the accuracy of cos.
// -2 log(u1) is held at zero or above, because the device's log near u1 = 1
// may err past zero.
fn normal_f32(u1_draw: f32, u2: f32) -> f32 {
    let u1 = max(u1_draw, BOX_MULLER_FLOOR);
    let r = sqrt(max(-2.0 * log(u1), 0.0));
    let theta = clamp(TWO_PI * (u2 - 0.5), -PI_BELOW, PI_BELOW);
    return r * -cos(theta);
}

// The branch-scale factor exp((u - 1/2) w), rounded to float32, computed as
// 1 + expm1 in float-float.
fn scale_factor(u: f32) -> f32 {
    let x = ff_mul_f(SCALE_WIDTH, u - 0.5);
    return ff_add(vec2<f32>(1.0, 0.0), ff_expm1(x)).x;
}
