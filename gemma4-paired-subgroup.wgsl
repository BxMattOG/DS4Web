enable subgroups;
requires subgroup_id;

// Same paired Q4_0 layout as gemma4-paired.wgsl, with 32-lane subgroups.
@group(0) @binding(0) var<storage, read> weights: array<u32>;
override blocks: u32;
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
            sum += scales.x * block_dot(payload, b, lane % 4u);
            sum += scales.y * block_dot(payload, b + 8u, lane % 4u);
        }
    }
    let total = subgroupAdd(sum);
    if (valid && lane == 0u) { output[span.y + row] = total; }
}
