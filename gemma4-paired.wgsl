// Dedicated FFN benchmark. Each Q4_0 row has a multiple of 16 blocks.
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

fn block_dot(payload: u32, b: u32, part: u32) -> f32 {
    let v = b * 8u + part;
    let raw = vec4<u32>(weights[payload + b * 4u + part]) >> vec4<u32>(0u, 8u, 16u, 24u);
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
            sum += scales.x * block_dot(payload, b, lane % 4u);
            sum += scales.y * block_dot(payload, b + 8u, lane % 4u);
        }
    }
    lanes[tid] = sum;
    workgroupBarrier();
    if (valid && lane == 0u) {
        let even = reduce_eight(tid) + reduce_eight(tid + 2u);
        let odd = reduce_eight(tid + 1u) + reduce_eight(tid + 3u);
        output[span.y + row] = even + odd;
    }
}
