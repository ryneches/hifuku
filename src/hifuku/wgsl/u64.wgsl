// Unsigned 64-bit integers as vec2<u32>(low, high).  WGSL has no 64-bit
// integer type.  Every operation here is exact, modulo 2^64, for every count.
//
// WGSL takes a shift count modulo 32, so a shift by 32 to 63 is written as a
// move between the words, a shift by 0 returns its operand, and a shift by 64
// or more returns 0.  A rotation by k is a rotation by k mod 64.

fn u64_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let low = a.x + b.x;
    return vec2<u32>(low, a.y + b.y + select(0u, 1u, low < a.x));
}

fn u64_sub(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    return vec2<u32>(a.x - b.x, a.y - b.y - select(0u, 1u, a.x < b.x));
}

// The full 64-bit product of two 32-bit words, by 16-bit halves.  Each
// partial product is below 2^32, `middle` is below 3 * 2^16, and the high
// word cannot overflow because the full product is below 2^64.
fn u32_wide_mul(a: u32, b: u32) -> vec2<u32> {
    let a0 = a & 0xFFFFu;
    let a1 = a >> 16u;
    let b0 = b & 0xFFFFu;
    let b1 = b >> 16u;
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;
    let middle = (p00 >> 16u) + (p01 & 0xFFFFu) + (p10 & 0xFFFFu);
    let low = (p00 & 0xFFFFu) | (middle << 16u);
    let high = p11 + (p01 >> 16u) + (p10 >> 16u) + (middle >> 16u);
    return vec2<u32>(low, high);
}

// The low 64 bits of a * b.
fn u64_mul(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let p = u32_wide_mul(a.x, b.x);
    return vec2<u32>(p.x, p.y + a.x * b.y + a.y * b.x);
}

fn u64_shl(a: vec2<u32>, k: u32) -> vec2<u32> {
    if (k == 0u) { return a; }
    if (k >= 64u) { return vec2<u32>(0u, 0u); }
    if (k >= 32u) { return vec2<u32>(0u, a.x << (k - 32u)); }
    return vec2<u32>(a.x << k, (a.y << k) | (a.x >> (32u - k)));
}

fn u64_shr(a: vec2<u32>, k: u32) -> vec2<u32> {
    if (k == 0u) { return a; }
    if (k >= 64u) { return vec2<u32>(0u, 0u); }
    if (k >= 32u) { return vec2<u32>(a.y >> (k - 32u), 0u); }
    return vec2<u32>((a.x >> k) | (a.y << (32u - k)), a.y >> k);
}

fn u64_rotl(a: vec2<u32>, k: u32) -> vec2<u32> {
    let r = k & 63u;
    if (r == 0u) { return a; }
    return u64_shl(a, r) | u64_shr(a, 64u - r);
}

fn u64_lt(a: vec2<u32>, b: vec2<u32>) -> bool {
    return a.y < b.y || (a.y == b.y && a.x < b.x);
}

fn u64_eq(a: vec2<u32>, b: vec2<u32>) -> bool {
    return a.x == b.x && a.y == b.y;
}

fn u64_min(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    if (u64_lt(b, a)) { return b; }
    return a;
}
