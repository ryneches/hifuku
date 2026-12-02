// xoroshiro128+, as Numba's xoroshiro128p_next advances it, on 64-bit words
// held as vec2<u32>.  The host seeds the states, as hifuku.wgsl.xoroshiro
// describes.  A walker's state in storage is four u32 words: s0 low, s0 high,
// s1 low, s1 high.
// Ref: blackman2021scrambled.

struct Xoroshiro {
    s0: vec2<u32>,
    s1: vec2<u32>,
}

fn xoroshiro_next(state: ptr<function, Xoroshiro>) -> vec2<u32> {
    let s0 = (*state).s0;
    let s1 = (*state).s1 ^ s0;
    let result = u64_add(s0, (*state).s1);
    (*state).s0 = u64_rotl(s0, 55u) ^ s1 ^ u64_shl(s1, 14u);
    (*state).s1 = u64_rotl(s1, 36u);
    return result;
}

// The top 24 bits times UNIT_FLOAT32_SCALE (2^-24): a float32 uniform in
// [0, 1), as the CUDA engine draws it.  Both steps are exact.
// hifuku.wgsl.library puts the constant before this file, from
// hifuku.constants._UNIT_FLOAT32_SCALE.
fn uniform_f32(state: ptr<function, Xoroshiro>) -> f32 {
    return f32(u64_shr(xoroshiro_next(state), 40u).x) * UNIT_FLOAT32_SCALE;
}
