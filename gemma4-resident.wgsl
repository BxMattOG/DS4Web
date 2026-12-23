@group(0) @binding(0) var<storage, read> source: array<f32>;
@group(0) @binding(1) var<storage, read> scale: array<f32>;
@group(0) @binding(2) var<storage, read_write> result: array<f32>;
@group(0) @binding(3) var<uniform> norm: vec4<f32>; // epsilon and layer output scale

var<workgroup> partial: array<f32, 64>;

fn inverse_rms(sum: f32, lane: u32, width: u32) -> f32 {
    partial[lane] = sum;
    workgroupBarrier();
    for (var step = 32u; step > 0u; step >>= 1u) {
        if (lane < step) { partial[lane] += partial[lane + step]; }
        workgroupBarrier();
    }
    return 1.0 / sqrt(partial[0] / f32(width) + norm.x);
}

fn apply_norm(row: u32, lane: u32, residual: bool) {
    let width = arrayLength(&scale);
    let start = row * width;
    var sum = 0.0;
    for (var i = lane; i < width; i += 64u) { sum += source[start + i] * source[start + i]; }
    let inv = inverse_rms(sum, lane, width);
    for (var i = lane; i < width; i += 64u) {
        let at = start + i;
        let x = (source[at] * inv) * scale[i];
        if (residual) { result[at] = (result[at] + x) * norm.y; }
        else { result[at] = x; }
    }
}

@compute @workgroup_size(64)
fn gemma_norm(@builtin(local_invocation_index) lane: u32) {
    apply_norm(0u, lane, false);
}

@compute @workgroup_size(64)
fn gemma_residual(@builtin(local_invocation_index) lane: u32) {
    apply_norm(0u, lane, true);
}

@compute @workgroup_size(64)
fn gemma_prefill_norm(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    apply_norm(group.x, lane, false);
}

@compute @workgroup_size(64)
fn gemma_prefill_residual(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    apply_norm(group.x, lane, true);
}

@group(0) @binding(4) var<storage, read> q: array<f32>;
@group(0) @binding(5) var<storage, read> k: array<f32>;
@group(0) @binding(6) var<storage, read> v: array<f32>;
@group(0) @binding(7) var<storage, read> qk_scale: array<f32>;
@group(0) @binding(8) var<storage, read> phase: array<vec2<f32>>;
@group(0) @binding(9) var<storage, read_write> query: array<u32>;
@group(0) @binding(10) var<storage, read_write> kv: array<u32>;
@group(0) @binding(11) var<uniform> attention: vec4<u32>; // width, Q heads, KV heads, window
@group(0) @binding(12) var<uniform> position: vec4<u32>; // absolute position, global page row

override kv_half: bool = false;

fn component(kind: u32, at: u32) -> f32 {
    if (kind == 0u) { return q[at]; }
    if (kind == 1u) { return k[at]; }
    return v[at];
}

fn rotate_qk(kind: u32, base: u32, token: u32, inv: f32, i: u32) -> vec2<f32> {
    let width = attention.x;
    let half = width / 2u;
    let a = (component(kind, base + i) * inv) * qk_scale[kind * width + i];
    let b = (component(kind, base + half + i) * inv) * qk_scale[kind * width + half + i];
    let rot = phase[token * half + i];
    return vec2<f32>(a * rot.x - b * rot.y, b * rot.x + a * rot.y);
}

fn write_qkv(group: vec3<u32>, lane: u32, prefill: bool) {
    let width = attention.x;
    let q_heads = attention.y;
    let kv_heads = attention.z;
    let token = select(0u, group.y, prefill);
    let p = position.x + token;
    var kind = 0u;
    var head = group.x;
    if (group.x >= q_heads + kv_heads) {
        kind = 2u;
        head -= q_heads + kv_heads;
    } else if (group.x >= q_heads) {
        kind = 1u;
        head -= q_heads;
    }
    let in_base = (token * select(kv_heads, q_heads, kind == 0u) + head) * width;
    let q_base = token * (width * q_heads + 2u);
    let stride = width * kv_heads * 2u;
    var slot = position.y + token;
    if (attention.w != 0u) {
        let rows = arrayLength(&kv) * select(1u, 2u, kv_half) / stride;
        if (!prefill) { slot = p % rows; }
        else if (slot >= rows) { slot -= rows; }
    }
    let kv_base = slot * stride + head * width;
    var sum = 0.0;
    for (var i = lane; i < width; i += 64u) {
        let x = component(kind, in_base + i);
        sum += x * x;
    }
    let inv = inverse_rms(sum, lane, width);
    if (kind == 2u) {
        let base = kv_base + width * kv_heads;
        if (kv_half) {
            for (var i = lane * 2u; i < width; i += 128u) {
                kv[(base + i) / 2u] = pack2x16float(vec2<f32>(v[in_base + i], v[in_base + i + 1u]) * inv);
            }
        } else {
            for (var i = lane; i < width; i += 64u) { kv[base + i] = bitcast<u32>(v[in_base + i] * inv); }
        }
        return;
    }
    let half = width / 2u;
    // One writer owns two adjacent rotations and both packed words.
    // Compact GPU heads are divisible by four, including the final pair.
    if (kv_half && kind == 1u) {
        for (var i = lane * 2u; i < half; i += 128u) {
            let a = rotate_qk(kind, in_base, token, inv, i);
            let b = rotate_qk(kind, in_base, token, inv, i + 1u);
            kv[(kv_base + i) / 2u] = pack2x16float(vec2<f32>(a.x, b.x));
            kv[(kv_base + half + i) / 2u] = pack2x16float(vec2<f32>(a.y, b.y));
        }
        return;
    }
    for (var i = lane; i < half; i += 64u) {
        let pair = bitcast<vec2<u32>>(rotate_qk(kind, in_base, token, inv, i));
        if (kind == 0u) {
            query[q_base + head * width + i] = pair.x;
            query[q_base + head * width + half + i] = pair.y;
        } else {
            kv[kv_base + i] = pair.x;
            kv[kv_base + half + i] = pair.y;
        }
    }
    if (group.x == 0u && lane == 0u) {
        let window = attention.w;
        query[q_base + width * q_heads] = select(0u, p + 1u - window, window > 0u && p + 1u > window);
        query[q_base + width * q_heads + 1u] = p + 1u;
    }
}

@compute @workgroup_size(64)
fn gemma_write_qkv(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    write_qkv(group, lane, false);
}

@compute @workgroup_size(64)
fn gemma_prefill_qkv(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    write_qkv(group, lane, true);
}

@group(0) @binding(13) var<storage, read> embedding_weights: array<u32>;
@group(0) @binding(14) var<uniform> embedding_row: vec4<u32>; // row byte offset, GGML type, unused, input scale

fn embed_value(i: u32, at: u32, q4: bool) -> f32 {
    let block = at + (i >> 5u) * select(34u, 18u, q4);
    let lane = i & 31u;
    let offset = block + 2u + select(lane, lane & 15u, q4);
    let byte = (embedding_weights[offset >> 2u] >> ((offset & 3u) * 8u)) & 255u;
    let value = select(i32(byte ^ 128u) - 128, i32((byte >> ((lane >> 4u) * 4u)) & 15u) - 8, q4);
    let d = unpack2x16float(embedding_weights[block >> 2u])[(block >> 1u) & 1u];
    return d * f32(value);
}

@compute @workgroup_size(128)
fn gemma_embed(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= arrayLength(&result)) { return; }
    result[i] = embed_value(i, embedding_row.x, embedding_row.y == 2u) * bitcast<f32>(embedding_row.w);
}

struct GreedyCandidate {
    best: f32,
    runner_up: f32,
    id: u32,
    invalid: u32,
}

@group(0) @binding(15) var<storage, read> suppressed: array<u32>;
@group(0) @binding(16) var<storage, read_write> candidates: array<GreedyCandidate>;

var<workgroup> picks: array<GreedyCandidate, 128>;

fn empty_pick() -> GreedyCandidate {
    let low = -3.402823466e38f;
    return GreedyCandidate(low, low, 0xffffffffu, 0u);
}

fn combine_picks(a: GreedyCandidate, b: GreedyCandidate) -> GreedyCandidate {
    if (b.best > a.best || (b.best == a.best && b.id < a.id)) {
        return GreedyCandidate(b.best, max(a.best, b.runner_up), b.id, a.invalid | b.invalid);
    }
    return GreedyCandidate(a.best, max(a.runner_up, b.best), a.id, a.invalid | b.invalid);
}

fn reduce_picks(pick: GreedyCandidate, lane: u32) {
    picks[lane] = pick;
    workgroupBarrier();
    for (var step = 64u; step > 0u; step >>= 1u) {
        if (lane < step) { picks[lane] = combine_picks(picks[lane], picks[lane + step]); }
        workgroupBarrier();
    }
}

@compute @workgroup_size(128)
fn gemma_greedy_candidates(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    var pick = empty_pick();
    for (var i = lane; i < 1024u; i += 128u) {
        let id = group.x * 1024u + i;
        if (id >= arrayLength(&source)) { break; }
        let score = source[id];
        if ((bitcast<u32>(score) & 0x7f800000u) == 0x7f800000u) {
            pick.invalid = 1u;
        } else if ((suppressed[id >> 5u] & (1u << (id & 31u))) == 0u) {
            pick = combine_picks(pick, GreedyCandidate(score, empty_pick().best, id, 0u));
        }
    }
    reduce_picks(pick, lane);
    if (lane == 0u) { candidates[group.x] = picks[0]; }
}

@group(0) @binding(17) var<storage, read_write> next_pick: GreedyCandidate;
@group(0) @binding(18) var<storage, read_write> embed_dispatch: array<u32>;
@group(0) @binding(19) var<uniform> chain: vec4<u32>; // tile rows, row bytes, GGML type, input scale

@compute @workgroup_size(128)
fn gemma_greedy_chain(@builtin(local_invocation_index) lane: u32) {
    var pick = empty_pick();
    for (var i = lane; i < arrayLength(&candidates); i += 128u) {
        pick = combine_picks(pick, candidates[i]);
    }
    reduce_picks(pick, lane);
    let best = picks[0];
    if (lane == 0u) { next_pick = best; }
    for (var tile = lane; tile < arrayLength(&embed_dispatch) / 3u; tile += 128u) {
        embed_dispatch[3u * tile] = select(0u, (chain.y / select(34u, 18u, chain.z == 2u) + 3u) / 4u,
            best.id != 0xffffffffu && tile == best.id / chain.x);
        embed_dispatch[3u * tile + 1u] = 1u;
        embed_dispatch[3u * tile + 2u] = 1u;
    }
}

@compute @workgroup_size(128)
fn gemma_embed_chained(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= arrayLength(&result)) { return; }
    let at = (next_pick.id % chain.x) * chain.y;
    result[i] = embed_value(i, at, chain.z == 2u) * bitcast<f32>(chain.w);
}
