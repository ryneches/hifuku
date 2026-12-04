// Exact counters for the elite pool.  WGSL has 32-bit atomics only, so a
// 64-bit counter is a pair of atomic<u32> words, low word first, and an add
// to it is written for each buffer by atomic_i64_source in library.py.  A
// signed 64-bit value is a vec2<u32>(low, high) in two's complement, so one
// add serves both signs.

// A signed 32-bit integer as a 64-bit value: the high word is all ones for a
// negative value and zero otherwise.
fn i64_from_i32(x: i32) -> vec2<u32> {
    return vec2<u32>(bitcast<u32>(x), select(0u, 0xFFFFFFFFu, x < 0));
}

// A float32 as a u32 whose unsigned order is the order of the floats.  A
// NaN maps to 0, below every other value, so that an atomic maximum never
// picks one.  The NaN test reads the bits, because WGSL lets an
// implementation assume that a float comparison sees no NaN.
fn ordered_u32(f: f32) -> u32 {
    let b = bitcast<u32>(f);
    if ((b & 0x7FFFFFFFu) > 0x7F800000u) {
        return 0u;
    }
    return b ^ select(0x80000000u, 0xFFFFFFFFu, (b >> 31u) == 1u);
}
