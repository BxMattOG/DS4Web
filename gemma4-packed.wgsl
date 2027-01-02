@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> input: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<uniform> shape: vec4<u32>; // columns, packed row stride, GGML type, batch
@group(0) @binding(4) var<uniform> span: vec4<u32>; // fuse GeGLU, first output row, output width, unused

var<workgroup> partial: array<vec4<f32>, 64>;
var<workgroup> decode_partial: array<f32, 32>;
const shifts = vec4<u32>(0u, 8u, 16u, 24u);

fn packed_word(at: u32) -> u32 {
    let index = at >> 2u;
    let word = weights[index];
    if ((at & 2u) == 0u) { return word; }
    return (word >> 16u) | (weights[index + 1u] << 16u);
}

fn half_scale(at: u32) -> f32 {
    return unpack2x16float(weights[at >> 2u])[(at >> 1u) & 1u];
}

fn signed_bytes(at: u32) -> vec4<f32> {
    let raw = vec4<u32>(packed_word(at)) >> shifts;
    return vec4<f32>((raw & vec4<u32>(255u)) ^ vec4<u32>(128u)) - vec4<f32>(128.0);
}

struct PackedPair {
    lo: vec4<f32>,
    hi: vec4<f32>,
}

fn decode_q4_pair(word: u32) -> PackedPair {
    let raw = vec4<u32>(word) >> shifts;
    return PackedPair(vec4<f32>(raw & vec4<u32>(15u)) - vec4<f32>(8.0),
        vec4<f32>((raw >> vec4<u32>(4u)) & vec4<u32>(15u)) - vec4<f32>(8.0));
}

fn packed_pair(word: u32, q4: bool) -> PackedPair {
    if (q4) { return decode_q4_pair(packed_word(word)); }
    return PackedPair(signed_bytes(word), signed_bytes(word + 16u));
}

fn apply4(w: vec4<f32>, at: u32, vectors: u32, n_tokens: u32) -> vec4<f32> {
    var sum = vec4<f32>(dot(w, input[at]), 0.0, 0.0, 0.0);
    if (n_tokens > 1u) { sum.y = dot(w, input[at + vectors]); }
    if (n_tokens > 2u) { sum.z = dot(w, input[at + 2u * vectors]); }
    if (n_tokens > 3u) { sum.w = dot(w, input[at + 3u * vectors]); }
    return sum;
}

fn geglu(x: f32, up: f32) -> f32 {
    let z = 0.7978845608028654 * (x + 0.044715 * x * x * x);
    return (0.5 * x * (1.0 + tanh(clamp(z, -20.0, 20.0)))) * up;
}

// Tiled, subgroup and floating-point projections can require a separate activation.
@compute @workgroup_size(128)
fn gemma_geglu(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= arrayLength(&output)) { return; }
    output[i] = geglu(output[i], bitcast<f32>(weights[i]));
}

// The up dispatch follows the gate dispatch. Each output element has a
// single writer, so it can consume its own gate value in place.
fn store_projection(index: u32, value: f32) {
    if (span.x == 0u) {
        output[index] = value;
    } else {
        output[index] = geglu(output[index], value);
    }
}

// Fold 32 lanes into eight disjoint sums, then finish in lane zero.
// Keep the original 16, 8, 4, 2, 1 pairings with two barriers instead of six.
fn fold8(i: u32) {
    partial[i] = (partial[i] + partial[i + 16u]) + (partial[i + 8u] + partial[i + 24u]);
}

fn finish8(base: u32) -> vec4<f32> {
    let even = (partial[base] + partial[base + 4u]) + (partial[base + 2u] + partial[base + 6u]);
    let odd = (partial[base + 1u] + partial[base + 5u]) + (partial[base + 3u] + partial[base + 7u]);
    return even + odd;
}

@compute @workgroup_size(32)
fn gemma_packed(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    // Four lanes read adjacent words of each block, reusing them for up to four tokens.
    let token = group.y * 4u;
    let n_tokens = min(4u, shape.w - token);
    let vectors = shape.x / 4u;
    let blocks = shape.x / 32u;
    let row = group.x * shape.y;
    let part = lane % 4u;
    let q4 = shape.z == 2u;
    let bytes = select(34u, 18u, q4);
    var sum = vec4<f32>(0.0);
    for (var b = lane / 4u; b < blocks; b += 8u) {
        let offset = row + b * bytes;
        let at = token * vectors + b * 8u + part;
        let w = packed_pair(offset + 2u + part * 4u, q4);
        sum += half_scale(offset) * (apply4(w.lo, at, vectors, n_tokens) + apply4(w.hi, at + 4u, vectors, n_tokens));
    }
    partial[lane] = sum;
    workgroupBarrier();
    if (lane < 8u) { fold8(lane); }
    workgroupBarrier();
    if (lane == 0u) {
        let row_index = span.y + group.x;
        let result = finish8(0u);
        for (var i = 0u; i < n_tokens; i++) {
            store_projection((token + i) * span.z + row_index, result[i]);
        }
    }
}

// An uneven batch ends with an overlapping group of eight valid input rows.
// Only store its new rows, keeping the packed inner loop branch-free and
// giving each output (including an in-place GeGLU) exactly one writer.
@compute @workgroup_size(32)
fn gemma_packed_eight(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let first_token = group.y * 8u;
    let token = min(first_token, shape.w - 8u);
    let skip = first_token - token;
    let vectors = shape.x / 4u;
    let row = group.x * shape.y;
    let part = lane % 4u;
    let q4 = shape.z == 2u;
    let bytes = select(34u, 18u, q4);
    var first = vec4<f32>(0.0);
    var second = vec4<f32>(0.0);
    for (var b = lane / 4u; b < shape.x / 32u; b += 8u) {
        let offset = row + b * bytes;
        let a = token * vectors + b * 8u + part;
        let c = a + 4u * vectors;
        let w = packed_pair(offset + 2u + part * 4u, q4);
        let scale = half_scale(offset);
        first += scale * (apply4(w.lo, a, vectors, 4u) + apply4(w.hi, a + 4u, vectors, 4u));
        second += scale * (apply4(w.lo, c, vectors, 4u) + apply4(w.hi, c + 4u, vectors, 4u));
    }
    partial[lane] = first;
    partial[32u + lane] = second;
    workgroupBarrier();
    if (lane < 8u) {
        fold8(lane);
        fold8(lane + 32u);
    }
    workgroupBarrier();
    if (lane == 0u) {
        let lo = finish8(0u);
        let hi = finish8(32u);
        for (var i = 0u; i < 4u; i++) {
            let at = (token + i) * span.z + span.y + group.x;
            if (i >= skip) { store_projection(at, lo[i]); }
            if (i + 4u >= skip) { store_projection(at + 4u * span.z, hi[i]); }
        }
    }
}

// A pair of adjacent output rows shares each eight-token input slice.
// Columns 0,1 hold tokens 0..3,4..7 for the first row and 2,3 for the next.
var<workgroup> pair_partial: array<mat4x4<f32>, 32>;

fn row_dots(a: PackedPair, b: PackedPair, at: u32) -> vec2<f32> {
    let lo = input[at];
    let hi = input[at + 4u];
    return vec2<f32>(dot(a.lo, lo) + dot(a.hi, hi), dot(b.lo, lo) + dot(b.hi, hi));
}

fn four_dots(a: PackedPair, b: PackedPair, at: u32, stride: u32) -> mat2x4<f32> {
    return transpose(mat4x2<f32>(row_dots(a, b, at), row_dots(a, b, at + stride),
        row_dots(a, b, at + 2u * stride), row_dots(a, b, at + 3u * stride)));
}

@compute @workgroup_size(32)
fn gemma_ffn_pairs(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let first_token = group.y * 8u;
    let token = min(first_token, shape.w - 8u);
    let skip = first_token - token;
    let vectors = shape.x / 4u;
    let rows = arrayLength(&weights) * 4u / shape.y;
    let row = group.x * 2u;
    let part = lane % 4u;
    // A tile can end in a single row. Read it twice and only write it once.
    let next = min(row + 1u, rows - 1u);
    var sum: mat4x4<f32>;
    for (var block = lane / 4u; block < shape.x / 32u; block += 8u) {
        let a = row * shape.y + block * 18u;
        let b = next * shape.y + block * 18u;
        let wa = decode_q4_pair(packed_word(a + 2u + part * 4u));
        let wb = decode_q4_pair(packed_word(b + 2u + part * 4u));
        let sa = half_scale(a);
        let sb = half_scale(b);
        let at = token * vectors + block * 8u + part;
        let low = four_dots(wa, wb, at, vectors);
        let high = four_dots(wa, wb, at + 4u * vectors, vectors);
        sum += mat4x4<f32>(low[0] * sa, high[0] * sa, low[1] * sb, high[1] * sb);
    }
    pair_partial[lane] = sum;
    workgroupBarrier();
    if (lane < 8u) {
        pair_partial[lane] = (pair_partial[lane] + pair_partial[lane + 16u])
            + (pair_partial[lane + 8u] + pair_partial[lane + 24u]);
    }
    workgroupBarrier();
    if (lane == 0u) {
        let even = (pair_partial[0] + pair_partial[4]) + (pair_partial[2] + pair_partial[6]);
        let odd = (pair_partial[1] + pair_partial[5]) + (pair_partial[3] + pair_partial[7]);
        let result = even + odd;
        for (var i = 0u; i < 4u; i++) {
            let at = (token + i) * span.z + span.y + row;
            if (i >= skip) {
                store_projection(at, result[0][i]);
                if (row != next) { store_projection(at + 1u, result[2][i]); }
            }
            if (i + 4u >= skip) {
                store_projection(at + 4u * span.z, result[1][i]);
                if (row != next) { store_projection(at + 4u * span.z + 1u, result[3][i]); }
            }
        }
    }
}

@group(0) @binding(5) var<storage, read> ffn_up_weights: array<u32>;

fn ffn_up_word(at: u32) -> u32 {
    let index = at >> 2u;
    let word = ffn_up_weights[index];
    if ((at & 2u) == 0u) { return word; }
    return (word >> 16u) | (ffn_up_weights[index + 1u] << 16u);
}

@compute @workgroup_size(32)
fn gemma_prefill_gate_up_q4(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let token = group.y * 4u;
    let n_tokens = min(4u, shape.w - token);
    let vectors = shape.x / 4u;
    let row = group.x * shape.y;
    let part = lane % 4u;
    var gate = vec4<f32>(0.0);
    var up = vec4<f32>(0.0);
    for (var b = lane / 4u; b < shape.x / 32u; b += 8u) {
        let offset = row + b * 18u;
        let packed = offset + 2u + part * 4u;
        let g = decode_q4_pair(packed_word(packed));
        let u = decode_q4_pair(ffn_up_word(packed));
        let gs = half_scale(offset);
        let us = unpack2x16float(ffn_up_weights[offset >> 2u])[(offset >> 1u) & 1u];
        let at = token * vectors + b * 8u + part;
        for (var i = 0u; i < n_tokens; i++) {
            let lo = input[at + i * vectors];
            let hi = input[at + i * vectors + 4u];
            gate[i] += gs * (dot(g.lo, lo) + dot(g.hi, hi));
            up[i] += us * (dot(u.lo, lo) + dot(u.hi, hi));
        }
    }
    partial[lane] = gate;
    partial[32u + lane] = up;
    workgroupBarrier();
    for (var step = 16u; step > 0u; step >>= 1u) {
        if (lane < step) {
            partial[lane] += partial[lane + step];
            partial[32u + lane] += partial[32u + lane + step];
        }
        workgroupBarrier();
    }
    if (lane == 0u) {
        let row_index = span.y + group.x;
        for (var i = 0u; i < n_tokens; i++) {
            output[(token + i) * span.z + row_index] = geglu(partial[0][i], partial[32][i]);
        }
    }
}

@compute @workgroup_size(32)
fn gemma_packed_decode(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let row = group.x * shape.y;
    let part = lane % 4u;
    let q4 = shape.z == 2u;
    let bytes = select(34u, 18u, q4);
    var sum = 0.0;
    for (var b = lane / 4u; b < shape.x / 32u; b += 8u) {
        let offset = row + b * bytes;
        let at = b * 8u + part;
        let w = packed_pair(offset + 2u + part * 4u, q4);
        sum += half_scale(offset) * (dot(w.lo, input[at]) + dot(w.hi, input[at + 4u]));
    }
    decode_partial[lane] = sum;
    workgroupBarrier();
    if (lane < 8u) {
        decode_partial[lane] = (decode_partial[lane] + decode_partial[lane + 16u])
            + (decode_partial[lane + 8u] + decode_partial[lane + 24u]);
    }
    workgroupBarrier();
    if (lane == 0u) {
        let even = (decode_partial[0] + decode_partial[4]) + (decode_partial[2] + decode_partial[6]);
        let odd = (decode_partial[1] + decode_partial[5]) + (decode_partial[3] + decode_partial[7]);
        store_projection(span.y + group.x, even + odd);
    }
}

override compact_prefill_tail: bool = false;
const prefill_rows = 16u;
const prefill_vectors = 32u;
const prefill_threads = 128u;

var<workgroup> tile_weights: array<vec4<f32>, prefill_rows * prefill_vectors>;
var<workgroup> tile_input: array<vec4<f32>, 16u * prefill_vectors>;

@compute @workgroup_size(prefill_threads)
fn gemma_packed_prefill(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let rows = arrayLength(&weights) * 4u / shape.y;
    let vectors = shape.x / 4u;
    let q4 = shape.z == 2u;
    let block_bytes = select(34u, 18u, q4);
    let first_row = prefill_rows * group.x;
    let first_token = 16u * group.y;
    let local_row = lane % prefill_rows;
    let local_token = lane / prefill_rows;
    // Only the last group can use a single accumulator per lane. Keep
    // cooperative weight loading and both barriers active for every lane.
    let compact = compact_prefill_tail && first_token + 8u >= shape.w;
    let tokens = select(16u, shape.w - first_token, compact);
    var low = 0.0;
    var high = 0.0;
    for (var base = 0u; base < vectors; base += prefill_vectors) {
        let pairs = prefill_vectors / 2u;
        for (var i = lane; i < prefill_rows * pairs; i += prefill_threads) {
            let row = i / pairs;
            let block = (i % pairs) / 4u;
            let part = i % 4u;
            let vector = block * 8u + part;
            var lo = vec4<f32>(0.0);
            var hi = vec4<f32>(0.0);
            if (first_row + row < rows && base + vector < vectors) {
                let at = (first_row + row) * shape.y + ((base / 8u) + block) * block_bytes;
                let scale = half_scale(at);
                let packed = packed_pair(at + 2u + part * 4u, q4);
                lo = packed.lo * scale;
                hi = packed.hi * scale;
            }
            tile_weights[vector * prefill_rows + row] = lo;
            tile_weights[(vector + 4u) * prefill_rows + row] = hi;
        }
        for (var i = lane; i < tokens * prefill_vectors; i += prefill_threads) {
            let token = first_token + i / prefill_vectors;
            let vector = base + i % prefill_vectors;
            var value = vec4<f32>(0.0);
            if (token < shape.w && vector < vectors) { value = input[token * vectors + vector]; }
            tile_input[i] = value;
        }
        workgroupBarrier();
        if (compact) {
            if (local_token < tokens) {
                for (var k = 0u; k < prefill_vectors; k++) {
                    let w = tile_weights[k * prefill_rows + local_row];
                    low += dot(w, tile_input[local_token * prefill_vectors + k]);
                }
            }
        } else {
            for (var k = 0u; k < prefill_vectors; k++) {
                let w = tile_weights[k * prefill_rows + local_row];
                low += dot(w, tile_input[local_token * prefill_vectors + k]);
                high += dot(w, tile_input[(local_token + 8u) * prefill_vectors + k]);
            }
        }
        workgroupBarrier();
    }
    if (first_row + local_row < rows) {
        let out = span.y + first_row + local_row;
        let token = first_token + local_token;
        if (token < shape.w) { output[token * span.z + out] = low; }
        if (token + 8u < shape.w) { output[(token + 8u) * span.z + out] = high; }
    }
}
