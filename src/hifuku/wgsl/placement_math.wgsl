// The arithmetic of the WGSL placement, as functions of their inputs alone,
// so that a test kernel can reach every branch.  hifuku.wgsl.placement.math_source
// puts the float-float library with ff_rsqrt and the constant RSQRT_MIN, the
// lower end of the domain of ff_rsqrt, before this file.
// The bounds are in docs/theory/algebra/higham2002accuracy-kuhner1994-residual-rounding.py.

fn ff_sub(x: vec2<f32>, y: vec2<f32>) -> vec2<f32> {
    return ff_add(x, -y);
}

// floor() of a float-float value: the high part's floor, one lower when the
// high part is an integer and the low part is negative.
fn ff_floor(q: vec2<f32>) -> i32 {
    var f = floor(q.x);
    if (f == q.x && q.y < 0.0) {
        f = f - 1.0;
    }
    return i32(f);
}

// B / sqrt(A C) as B rsqrt(A) rsqrt(C), or 0 when A or C is not positive.
// The cosine does not change when A is multiplied by 4^j and B by 2^j, so a
// sum of squared lengths A below the domain of ff_rsqrt is first scaled
// by 2^80, and B by 2^40, which ldexp does exactly while the low parts are
// normal.  That holds for A >= 2^-100; below it, where every restricted split
// is shorter than about 1e-15 and the sum itself has lost its digits to
// flushed products, A counts as zero.  The host refuses an anchor whose C
// lies outside the domain.
fn cosine_of(a: vec2<f32>, b: vec2<f32>, c: vec2<f32>) -> vec2<f32> {
    if (!(a.x > 0.0 && c.x > 0.0) || a.x < ldexp(RSQRT_MIN, -40)) {
        return vec2<f32>(0.0, 0.0);
    }
    var sa = a;
    var sb = b;
    if (a.x < RSQRT_MIN) {
        sa = vec2<f32>(ldexp(a.x, 80), ldexp(a.y, 80));
        sb = vec2<f32>(ldexp(b.x, 40), ldexp(b.y, 40));
    }
    return ff_mul(ff_mul(sb, ff_rsqrt(sa)), ff_rsqrt(c));
}

// The squared distance (1 - w)(1 - min(1, cos)) + t rf, rf = 2 count - 2
// shared, clamped at zero, as normalized_s_sq_device forms it.  count is the
// split count 2 n - 3 of the restricted trees, shared the count of splits the
// two hold in common, and t = w / rf_max.  With rf zero, a cosine within
// ANCHOR_SNAP_C0 + ANCHOR_SNAP_C1 count of one reads as one, so a walker that
// is an anchor is at distance zero on every device (precision.anchor_snap).
fn squared_distance_of(a: vec2<f32>, b: vec2<f32>, c: vec2<f32>, t: vec2<f32>,
                       one_minus_w: vec2<f32>, count: i32, shared_count: i32) -> vec2<f32> {
    var cosine = cosine_of(a, b, c);
    if (cosine.x > 1.0 || (cosine.x == 1.0 && cosine.y > 0.0)) {
        cosine = vec2<f32>(1.0, 0.0);
    }
    let rf = 2 * count - 2 * shared_count;
    if (rf == 0 && ff_sub(vec2<f32>(1.0, 0.0), cosine).x
                   <= ANCHOR_SNAP_C0 + ANCHOR_SNAP_C1 * f32(count)) {
        cosine = vec2<f32>(1.0, 0.0);
    }
    var s2 = ff_add(ff_mul(one_minus_w, ff_sub(vec2<f32>(1.0, 0.0), cosine)),
                    ff_mul_f(t, f32(rf)));
    if (s2.x < 0.0 || (s2.x == 0.0 && s2.y < 0.0)) {
        s2 = vec2<f32>(0.0, 0.0);
    }
    return s2;
}

// z = sqrt(-c) as (-c) rsqrt(-c), or 0 when -c lies below the domain of
// ff_rsqrt; the bound of z^2 carries that floor.
fn residual_z(neg_c: vec2<f32>) -> vec2<f32> {
    if (neg_c.x < RSQRT_MIN) {
        return vec2<f32>(0.0, 0.0);
    }
    return ff_mul(neg_c, ff_rsqrt(neg_c));
}
