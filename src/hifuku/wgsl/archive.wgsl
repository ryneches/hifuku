// The elite pool: placement of a batch of candidates, the move tally and the
// smallest elite.  Each section below is one kernel; hifuku/wgsl/archive.py
// puts the layout constants and the bindings of the section before it.  The
// rules are those of hifuku/gpu_archive.py: a new cell claims a pool slot
// while slots remain, the incumbent elite wins every tie, and among equal
// candidates the highest index wins.
//
// Buffers, each a structure of arrays at the offsets of the header:
//   cand        per candidate: niche, fitness, z (two words), slot, outcome,
//               gain (two words), move, flag, parent fitness
//   cand_state  the flat tree state of each candidate
//   pool        per slot: fitness, niche, z (two words)
//   pool_state  the flat tree state of each slot
//   slot_map    per cell: its slot, EMPTY_CELL or NO_ROOM
//   winners     per slot: the best ordered fitness, then the winner's index + 1
//   stats       slot count, dropped cells, best and smallest ordered fitness,
//               then 64-bit counters: the gain and the move tally
//   params      per dispatch: the candidate count, then the kernel's values

// @section common
fn invocation(id: vec3<u32>, groups: vec3<u32>) -> u32 {
    return id.x + id.y * groups.x * WORKGROUP;
}

fn cand_fit(i: u32) -> f32 {
    return bitcast<f32>(cand[C_FIT + i]);
}

fn cand_slot(i: u32) -> i32 {
    return bitcast<i32>(cand[C_SLOT + i]);
}

// @section gate
// The comparisons of the CUDA pool, made on the ordered words.  WGSL lets an
// implementation assume that a float comparison sees no NaN and no infinity,
// and a fitness can be -inf.  The ordered map preserves the order of every
// value but a NaN, which these tests exclude first; the gate is not zero, so
// the order of -0 and +0 does not arise.
fn is_nan(f: f32) -> bool {
    return (bitcast<u32>(f) & 0x7FFFFFFFu) > 0x7F800000u;
}

// CUDA: f <= -1e29, false for a NaN.
fn at_or_below_gate(f: f32) -> bool {
    return !is_nan(f) && ordered_u32(f) <= ordered_u32(GATE);
}

// CUDA: f < -1e29, the test for an empty slot.  A slot never holds a NaN.
fn below_gate(f: f32) -> bool {
    return ordered_u32(f) < ordered_u32(GATE);
}

// @section claim
// Give each cell that the batch reaches for the first time one pool slot.
// Each invocation that finds the cell at EMPTY_CELL writes NO_ROOM by
// exchange, and only the one that reads EMPTY_CELL back draws a slot, so one
// cell costs one slot however many candidates reach it.  An invocation that
// reads back a slot, which the winner stored after its exchange, writes the
// slot back; within this dispatch only claim reads the cell, so the cell ends
// at the winner's slot, or at NO_ROOM when the pool is full.  A candidate the
// gate rejected holds EMPTY_FITNESS and claims nothing; a NaN is not
// rejected, as in the CUDA pool.
//
// The exchange takes the place of atomicCompareExchangeWeak, for which the
// WGSL compiler of Safari (WebKit) emits Metal source that some Metal
// compilers refuse.
fn claim(i: u32) {
    if (i >= params[0]) { return; }
    if (at_or_below_gate(cand_fit(i))) { return; }
    let n = bitcast<i32>(cand[C_NICHE + i]);
    if (n == bitcast<i32>(params[1])) { return; }
    if (atomicLoad(&slot_map[u32(n)]) != EMPTY_CELL) { return; }
    let old = atomicExchange(&slot_map[u32(n)], NO_ROOM);
    if (old >= 0) { atomicStore(&slot_map[u32(n)], old); }
    if (old != EMPTY_CELL) { return; }
    let r = atomicAdd(&stats[S_SLOTS], 1u);
    if (r < CAP) {
        pool[P_NICHE + r] = bitcast<u32>(n);
        atomicStore(&slot_map[u32(n)], i32(r));
    } else {
        atomicAdd(&stats[S_DROPPED], 1u);
    }
}

// @section resolve
// Read each candidate's slot back, after every claim has been published.
fn resolve(i: u32) {
    if (i >= params[0]) { return; }
    let n = bitcast<i32>(cand[C_NICHE + i]);
    var s = -1;
    if (n != bitcast<i32>(params[1])) { s = atomicLoad(&slot_map[u32(n)]); }
    cand[C_SLOT + i] = bitcast<u32>(s);
}

// @section seed_winners
// Start the reduction of every slot the batch touches from its incumbent.
fn seed_winners(i: u32) {
    if (i >= params[0]) { return; }
    let s = cand_slot(i);
    if (s < 0) { return; }
    atomicStore(&winners[W_FIT + u32(s)], ordered_u32(bitcast<f32>(pool[P_FIT + u32(s)])));
    atomicStore(&winners[W_INDEX + u32(s)], 0u);
}

// @section best_fitness
fn best_fitness(i: u32) {
    if (i >= params[0]) { return; }
    let s = cand_slot(i);
    if (s < 0) { return; }
    atomicMax(&winners[W_FIT + u32(s)], ordered_u32(cand_fit(i)));
}

// @section best_index
// Among the candidates that reach the best fitness, the highest index wins.
// When the incumbent reaches it, no candidate does.
fn best_index(i: u32) {
    if (i >= params[0]) { return; }
    let s = cand_slot(i);
    if (s < 0) { return; }
    let o = ordered_u32(cand_fit(i));
    let incumbent = ordered_u32(bitcast<f32>(pool[P_FIT + u32(s)]));
    if (o == atomicLoad(&winners[W_FIT + u32(s)]) && o != incumbent) {
        atomicMax(&winners[W_INDEX + u32(s)], i + 1u);
    }
}

// @section write_winners
// An integer-valued float32 below 2^63 in magnitude as a 64-bit integer.
// The magnitude is split, because its part below 2^32 is exact in float32:
// it is the magnitude itself below 2^32, and above it a multiple of 2^9 below
// 2^32.  The low word of a negative value, 2^32 - |v| for a small |v|, is
// not, so the sign is applied to the 64-bit integer.
fn i64_from_integer_f32(v: f32) -> vec2<u32> {
    let m = abs(v);
    let high = floor(m * 0x1p-32f);
    let magnitude = vec2<u32>(u32(m - high * 0x1p32f), u32(high));
    if (v < 0.0) { return u64_sub(vec2<u32>(0u, 0u), magnitude); }
    return magnitude;
}

// The gain of a fitness `a` over `b` in units of 2^-GAIN_BITS, rounded half
// up.  TwoSum gives the difference exactly as s + e, and the scaling by a
// power of two keeps it exact.  Where both fitnesses are at least 8 in
// magnitude, s and e scale to integers and the gain is exact.  Elsewhere, for
// a difference below 2^43, the last addition rounds in float32 and the gain
// is within one unit of the exact scaled difference
// (docs/theory/algebra/higham2002accuracy-fixed-point-gain.py, item 5).
fn fixed_gain(a: f32, b: f32) -> vec2<u32> {
    let d = ff_two_sum(a, -b);
    let s = d.x * GAIN_SCALE;
    let e = d.y * GAIN_SCALE;
    let whole = floor(s);
    let part = s - whole;
    var rest = e;
    if (part != 0.0 || floor(e) != e) { rest = floor(part + e + 0.5); }
    return u64_add(i64_from_integer_f32(whole), i64_from_integer_f32(rest));
}

// The winner of each slot writes its fitness and residual; copy_states
// writes its state.  Every candidate writes its outcome: 0 placed nothing,
// 1 filled an empty slot, 2 improved an elite, with the gain of an
// improvement.
fn write_winners(i: u32) {
    if (i >= params[0]) { return; }
    cand[C_OUTCOME + i] = 0u;
    cand[C_GAIN + 2u * i] = 0u;
    cand[C_GAIN + 2u * i + 1u] = 0u;
    let s = cand_slot(i);
    if (s < 0) { return; }
    let slot = u32(s);
    if (atomicLoad(&winners[W_INDEX + slot]) != i + 1u) { return; }
    let old = bitcast<f32>(pool[P_FIT + slot]);
    let cf = cand_fit(i);
    pool[P_FIT + slot] = bitcast<u32>(cf);
    // The place: lambda1, lambda2 and z, three float-float pairs.
    for (var w = 0u; w < 6u; w++) {
        pool[P_PLACE + 6u * slot + w] = cand[C_PLACE + 6u * i + w];
    }
    if (!below_gate(old)) {
        let g = fixed_gain(cf, old);
        stats_add_i64(GAIN_PAIR, g);
        cand[C_OUTCOME + i] = 2u;
        cand[C_GAIN + 2u * i] = g.x;
        cand[C_GAIN + 2u * i + 1u] = g.y;
    } else {
        cand[C_OUTCOME + i] = 1u;
    }
    atomicMax(&stats[S_BEST], ordered_u32(cf));
}

// @section copy_states
// One workgroup per candidate: the workgroup of a slot's winner copies its
// state into the slot, each invocation striding over the words.  A losing
// candidate's workgroup stops after one test.
fn copy_states(i: u32) {
    let c = i / WORKGROUP;
    if (c >= params[0]) { return; }
    let s = cand_slot(c);
    if (s < 0) { return; }
    if (atomicLoad(&winners[W_INDEX + u32(s)]) != c + 1u) { return; }
    for (var word = i % WORKGROUP; word < SDIM; word = word + WORKGROUP) {
        pool_state[u32(s) * SDIM + word] = cand_state[c * SDIM + word];
    }
}

// @section tally_moves
// The signed 64-bit product of two 32-bit integers below 2^31 in magnitude.
fn i64_product(a: i32, b: i32) -> vec2<u32> {
    let p = u32_wide_mul(u32(abs(a)), u32(abs(b)));
    if ((a < 0) != (b < 0)) { return u64_sub(vec2<u32>(0u, 0u), p); }
    return p;
}

fn count(row: u32, column: u32, value: vec2<u32>) {
    stats_add_i64(MOVES_PAIR + row * N_COUNTERS + column, value);
}

// Add each candidate's outcome to the counters of its move type, with the
// columns of constants.MOVE_COUNTERS.  params: count, walk steps, the grid
// side, whether every parent counts as near the summit, and the float32
// threshold of a parent near the summit.
fn tally_moves(i: u32) {
    if (i >= params[0]) { return; }
    let one = vec2<u32>(1u, 0u);
    let k = cand[C_MOVE + i];
    let flag = cand[C_FLAG + i];
    count(k, 0u, one);
    if (flag == 1u || flag == 2u || flag == 3u) {
        count(k, flag, one);
    } else {
        let outcome = cand[C_OUTCOME + i];
        if (outcome == 1u) {
            count(k, 4u, one);
        } else if (outcome == 2u) {
            count(k, 5u, one);
            count(k, 7u, vec2<u32>(cand[C_GAIN + 2u * i], cand[C_GAIN + 2u * i + 1u]));
        } else {
            count(k, 6u, one);
        }
        let side = i32(params[2]);
        let n = bitcast<i32>(cand[C_NICHE + i]);
        let p = parent_niche[i / params[1]];
        let di = n / side - p / side;
        let dj = n % side - p % side;
        count(k, 9u, i64_from_i32(di));
        count(k, 10u, i64_from_i32(dj));
        count(k, 11u, i64_product(di, di));
        count(k, 12u, i64_product(dj, dj));
        count(k, 13u, i64_product(di, dj));
    }
    // CUDA: parent >= best - band in float64, false for a NaN.  The host
    // gives the float32 threshold, never +0, so the ordered words compare as
    // the floats do.
    let parent = bitcast<f32>(cand[C_PARENT_FIT + i]);
    let near = params[3] == 1u
        || ordered_u32(parent) >= ordered_u32(bitcast<f32>(params[4]));
    if (!is_nan(parent) && near) {
        count(k, 8u, one);
    }
}

// @section smallest_elite
// The smallest fitness over the occupied slots.  A claimed slot holds
// EMPTY_FITNESS until its first write, so the fitness is tested as well.
fn smallest_elite(i: u32) {
    if (i >= params[0]) { return; }
    let f = bitcast<f32>(pool[P_FIT + i]);
    if (ordered_u32(f) > ordered_u32(GATE)) { atomicMin(&stats[S_MIN], ordered_u32(f)); }
}
