// FFN down benchmarks. Paired scales require a multiple of 16 blocks per row.
// The first half-word of each 18-byte GGUF block is the scale.
@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(5) var<storage, read_write> packed: array<u32>;
override blocks: u32;

@compute @workgroup_size(64)
fn gemma_pair_scales(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let base = group.x * (blocks * 9u / 2u);
    for (var pair = tid; pair < blocks / 2u; pair += 64u) {
        // One lane visits b and b+8 on consecutive iterations in the original shader.
        let b = pair / 8u * 16u + pair % 8u;
        let src = base + b * 9u / 2u;
        let shift = (b & 1u) * 16u;
        packed[base + pair] = ((weights[src] >> shift) & 65535u) | ((weights[src + 36u] >> shift) << 16u);
        for (var i = 0u; i < 2u; i++) {
            let source = src + i * 36u;
            let dest = base + blocks / 2u + (b + i * 8u) * 4u;
            for (var j = 0u; j < 4u; j++) {
                let next = weights[source + j + 1u];
                packed[dest + j] = select((weights[source + j] >> 16u) | (next << 16u), next, shift != 0u);
            }
        }
    }
}

@group(0) @binding(1) var<storage, read> input: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<uniform> shape: vec4<u32>;
@group(0) @binding(4) var<uniform> span: vec4<u32>;

fn block_dot(word: u32, v: u32) -> f32 {
    let raw = vec4<u32>(word) >> vec4<u32>(0u, 8u, 16u, 24u);
    let lo = vec4<f32>(raw & vec4<u32>(15u)) - vec4<f32>(8.0);
    let hi = vec4<f32>((raw >> vec4<u32>(4u)) & vec4<u32>(15u)) - vec4<f32>(8.0);
    return dot(lo, input[v]) + dot(hi, input[v + 4u]);
}

var<workgroup> lanes: array<f32, 128>;

// Same reduction tree as gemma_packed_decode, four rows per workgroup.
fn reduce_eight(at: u32) -> f32 {
    let a = (lanes[at] + lanes[at + 16u]) + (lanes[at + 8u] + lanes[at + 24u]);
    let b = (lanes[at + 4u] + lanes[at + 20u]) + (lanes[at + 12u] + lanes[at + 28u]);
    return a + b;
}

fn store_down(row: u32, tid: u32, valid: bool, sum: f32) {
    let lane = tid % 32u;
    lanes[tid] = sum;
    workgroupBarrier();
    if (valid && lane == 0u) {
        let even = reduce_eight(tid) + reduce_eight(tid + 2u);
        let odd = reduce_eight(tid + 1u) + reduce_eight(tid + 3u);
        output[span.y + row] = even + odd;
    }
}

@compute @workgroup_size(128)
fn gemma_paired_down(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let row = group.x * 4u + tid / 32u;
    let lane = tid % 32u;
    let valid = row < arrayLength(&weights) * 4u / shape.y;
    let first = row * (blocks * 9u / 2u);
    let payload = first + blocks / 2u;
    var sum = 0.0;
    if (valid) {
        for (var b = lane / 4u; b < blocks; b += 16u) {
            let scales = unpack2x16float(weights[first + b / 16u * 8u + b % 8u]);
            let word = payload + b * 4u + lane % 4u;
            let v = b * 8u + lane % 4u;
            sum += scales.x * block_dot(weights[word], v);
            sum += scales.y * block_dot(weights[word + 32u], v + 64u);
        }
    }
    store_down(row, tid, valid, sum);
}

@compute @workgroup_size(128)
fn gemma_fixed_q4_down(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let row = group.x * 4u + tid / 32u;
    let lane = tid % 32u;
    let valid = row < arrayLength(&weights) * 4u / shape.y;
    // The original GGUF row interleaves a 2-byte scale with 16 payload bytes.
    // The block count and stride are pipeline constants. No repacking is needed.
    let first = row * (blocks * 18u);
    let part = lane % 4u;
    var sum = 0.0;
    if (valid) {
        for (var b = lane / 4u; b < blocks; b += 8u) {
            let at = first + b * 18u;
            let scale = unpack2x16float(weights[at >> 2u])[(at >> 1u) & 1u];
            let payload = at + 2u + part * 4u;
            let index = payload >> 2u;
            var word = weights[index];
            if ((payload & 2u) != 0u) {
                word = (word >> 16u) | (weights[index + 1u] << 16u);
            }
            sum += scale * block_dot(word, b * 8u + part);
        }
    }
    store_down(row, tid, valid, sum);
}
