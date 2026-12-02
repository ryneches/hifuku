// The search of a sorted table of split keys, as the CUDA engine's
// ref_index_device does it.  WGSL cannot pass a storage array to a function,
// so the table is read from the module-scope storage array `data`, which a
// kernel that includes this file declares:
//     @group(0) @binding(0) var<storage, read> data: array<u32>;
// Key i of a table that starts at word `base` is
// vec2<u32>(data[base + 2i], data[base + 2i + 1]), low word first.

// The position of `key` among the n sorted keys from word `base`, or -1.
fn ref_index(key: vec2<u32>, base: u32, n: i32) -> i32 {
    var lo = 0i;
    var hi = n - 1i;
    loop {
        if (lo > hi) { break; }
        let mid = (lo + hi) >> 1u;
        let at = base + 2u * u32(mid);
        let v = vec2<u32>(data[at], data[at + 1u]);
        if (u64_eq(v, key)) { return mid; }
        if (u64_lt(v, key)) { lo = mid + 1i; } else { hi = mid - 1i; }
    }
    return -1i;
}
