enable subgroups;
requires subgroup_id;

// FFN down benchmarks with 32-lane subgroups. Each pipeline specializes the block count.
@group(0) @binding(0) var<storage, read> weights: array<u32>;
override blocks: u32;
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

fn store_down(row: u32, lane: u32, valid: bool, sum: f32) {
    let total = subgroupAdd(sum);
    if (valid && lane == 0u) { output[span.y + row] = total; }
}

@compute @workgroup_size(128)
fn gemma_paired_down(@builtin(workgroup_id) group: vec3<u32>, @builtin(subgroup_id) warp: u32,
                     @builtin(subgroup_invocation_id) lane: u32) {
    let row = group.x * 4u + warp;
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
    store_down(row, lane, valid, sum);
}

@compute @workgroup_size(128)
fn gemma_fixed_q4_down(@builtin(workgroup_id) group: vec3<u32>, @builtin(subgroup_id) warp: u32,
                     @builtin(subgroup_invocation_id) lane: u32) {
    let row = group.x * 4u + warp;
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
    store_down(row, lane, valid, sum);
}
