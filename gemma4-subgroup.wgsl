enable subgroups;
requires subgroup_id;

@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> input: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<uniform> shape: vec4<u32>; // columns, packed row stride, GGML type, batch
@group(0) @binding(4) var<uniform> span: vec4<u32>; // unused, first output row, output width, unused

const shifts = vec4<u32>(0u, 8u, 16u, 24u);

fn packed_word(at: u32) -> u32 {
    let index = at >> 2u;
    let word = weights[index];
    if ((at & 2u) == 0u) { return word; }
    return (word >> 16u) | (weights[index + 1u] << 16u);
}

fn signed_bytes(at: u32) -> vec4<f32> {
    let raw = vec4<u32>(packed_word(at)) >> shifts;
    return vec4<f32>((raw & vec4<u32>(255u)) ^ vec4<u32>(128u)) - vec4<f32>(128.0);
}

@compute @workgroup_size(128)
fn gemma_subgroup(@builtin(workgroup_id) group: vec3<u32>, @builtin(subgroup_id) warp: u32,
                  @builtin(subgroup_invocation_id) lane: u32) {
    let row = group.x * 4u + warp;
    let valid = row < arrayLength(&weights) * 4u / shape.y;
    let first = row * shape.y;
    let part = lane % 4u;
    let bytes = select(34u, 18u, shape.z == 2u);
    var sum = 0.0;
    if (valid) {
        // Four lanes read each packed block together instead of walking one full block per lane.
        for (var block = lane / 4u; block < shape.x / 32u; block += 8u) {
            let offset = first + block * bytes;
            let weight = offset + 2u + part * 4u;
            let vec_index = block * 8u + part;
            var lo: vec4<f32>;
            var hi: vec4<f32>;
            if (shape.z == 2u) {
                let raw = vec4<u32>(packed_word(weight)) >> shifts;
                lo = vec4<f32>(raw & vec4<u32>(15u)) - vec4<f32>(8.0);
                hi = vec4<f32>((raw >> vec4<u32>(4u)) & vec4<u32>(15u)) - vec4<f32>(8.0);
            } else {
                lo = signed_bytes(weight);
                hi = signed_bytes(weight + 16u);
            }
            let scale = unpack2x16float(weights[offset >> 2u])[(offset >> 1u) & 1u];
            sum += scale * (dot(lo, input[vec_index]) + dot(hi, input[vec_index + 4u]));
        }
    }
    let dot_sum = subgroupAdd(sum);
    if (valid && lane == 0u) { output[span.y + row] = dot_sum; }
}
