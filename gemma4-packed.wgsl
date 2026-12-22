@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> input: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<uniform> shape: vec4<u32>; // columns, packed row stride, GGML type, batch
@group(0) @binding(4) var<uniform> span: vec4<u32>; // unused, first output row, output width, unused

var<workgroup> partial: array<vec4<f32>, 32>;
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
    for (var step = 16u; step > 0u; step >>= 1u) {
        if (lane < step) { partial[lane] += partial[lane + step]; }
        workgroupBarrier();
    }
    if (lane == 0u) {
        let row_index = span.y + group.x;
        for (var i = 0u; i < n_tokens; i++) {
            output[(token + i) * span.z + row_index] = partial[0][i];
        }
    }
}

@group(0) @binding(5) var<storage, read> ffn_up_weights: array<u32>;
var<workgroup> up_partial: array<vec4<f32>, 32>;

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
    up_partial[lane] = up;
    workgroupBarrier();
    for (var step = 16u; step > 0u; step >>= 1u) {
        if (lane < step) {
            partial[lane] += partial[lane + step];
            up_partial[lane] += up_partial[lane + step];
        }
        workgroupBarrier();
    }
    if (lane == 0u) {
        let row_index = span.y + group.x;
        for (var i = 0u; i < n_tokens; i++) {
            let x = partial[0][i];
            let z = 0.7978845608028654 * (x + 0.044715 * x * x * x);
            output[(token + i) * span.z + row_index] =
                (0.5 * x * (1.0 + tanh(clamp(z, -20.0, 20.0)))) * up_partial[0][i];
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
    for (var step = 16u; step > 0u; step >>= 1u) {
        if (lane < step) { decode_partial[lane] += decode_partial[lane + step]; }
        workgroupBarrier();
    }
    if (lane == 0u) { output[span.y + group.x] = decode_partial[0]; }
}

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
        for (var i = lane; i < 16u * prefill_vectors; i += prefill_threads) {
            let token = first_token + i / prefill_vectors;
            let vector = base + i % prefill_vectors;
            var value = vec4<f32>(0.0);
            if (token < shape.w && vector < vectors) { value = input[token * vectors + vector]; }
            tile_input[i] = value;
        }
        workgroupBarrier();
        for (var k = 0u; k < prefill_vectors; k++) {
            let w = tile_weights[k * prefill_rows + local_row];
            low += dot(w, tile_input[local_token * prefill_vectors + k]);
            high += dot(w, tile_input[(local_token + 8u) * prefill_vectors + k]);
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
