// A zero that the host writes at run time.  ff_opaque(x) returns x, but the
// compiler cannot prove it, so it cannot regroup operations across the call.
// The WGSL specification lets a compiler reassociate floating-point operations
// (section 15.7.5), which removes the error term of an error-free
// transformation.
@group(1) @binding(0) var<storage, read> ff_runtime: array<u32, 1>;

fn ff_opaque(x: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) | ff_runtime[0]);
}

// Each kernel calls ff_prelude() first.  It keeps ff_runtime in the pipeline
// layout when the kernel calls no function that reads it.
fn ff_prelude() {
    _ = ff_runtime[0];
}
