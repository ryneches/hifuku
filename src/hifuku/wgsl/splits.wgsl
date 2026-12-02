// The split keys of the survey engine, as hifuku.tree_io computes them on the
// host, on 64-bit words held as vec2<u32>.
// Ref: clarke2003incremental (Corollary 2, the additive multiset hash).

// The SplitMix64 finalizer of a global leaf index.
fn leaf_value(g: u32) -> vec2<u32> {
    var z = u64_add(vec2<u32>(g, 0u), vec2<u32>(0x7F4A7C15u, 0x9E3779B9u));
    z = u64_mul(z ^ u64_shr(z, 30u), vec2<u32>(0x1CE4E5B9u, 0xBF58476Du));
    z = u64_mul(z ^ u64_shr(z, 27u), vec2<u32>(0x133111EBu, 0x94D049BBu));
    return z ^ u64_shr(z, 31u);
}

// A clade's value combines its leaves' values by addition modulo 2^64.
fn combine_leaf_values(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    return u64_add(a, b);
}

// The value of the taxa a clade leaves out.
fn complement_value(full: vec2<u32>, part: vec2<u32>) -> vec2<u32> {
    return u64_sub(full, part);
}

// The key of the split above a clade: the smaller of the clade's value and
// its complement's, so that both sides of the split give one key.
fn split_key(clade: vec2<u32>, full: vec2<u32>) -> vec2<u32> {
    return u64_min(clade, complement_value(full, clade));
}
