@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<uniform> blocks_per_row: u32;

var<workgroup> partial: array<f32, 32>;

@compute @workgroup_size(32)
fn matvec(@builtin(workgroup_id) group: vec3<u32>,
          @builtin(local_invocation_index) lane: u32) {
    var sum = 0.0;
    let first_block = group.x * blocks_per_row;
    for (var b = 0u; b < blocks_per_row; b++) {
        // A 34-byte GGUF block alternates between the low and high half of a word.
        let offset = (first_block + b) * 34u;
        let halves = unpack2x16float(weights[offset >> 2u]);
        let scale = halves[(offset >> 1u) & 1u];
        let q_offset = offset + 2u + lane;
        let byte_bits = (weights[q_offset >> 2u] >> ((q_offset & 3u) * 8u)) & 255u;
        let q = i32(byte_bits ^ 128u) - 128;
        sum += (scale * f32(q)) * input[b * 32u + lane];
    }

    partial[lane] = sum;
    workgroupBarrier();
    for (var stride = 16u; stride > 0u; stride = stride >> 1u) {
        if (lane < stride) {
            partial[lane] += partial[lane + stride];
        }
        workgroupBarrier();
    }
    if (lane == 0u) {
        output[group.x] = partial[0];
    }
}
