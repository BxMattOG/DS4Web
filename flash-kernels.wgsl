@group(0) @binding(0) var<storage, read> data: array<u32>;
@group(0) @binding(1) var<storage, read> input: array<u32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<uniform> shape: vec4<u32>;
@group(0) @binding(4) var<storage, read> iq2_grid: array<u32>;
@group(0) @binding(5) var<uniform> expert_span: vec4<u32>;

var<workgroup> partial: array<f32, 32>;

fn byte_at(offset: u32) -> u32 {
    return (data[offset >> 2u] >> ((offset & 3u) * 8u)) & 255u;
}

fn half_at(offset: u32) -> f32 {
    return unpack2x16float(data[offset >> 2u])[(offset >> 1u) & 1u];
}

fn bf16_at(offset: u32) -> f32 {
    let shift = select(16u, 0u, (offset & 2u) != 0u);
    return bitcast<f32>((data[offset >> 2u] << shift) & 0xffff0000u);
}

fn word_at(offset: u32) -> u32 {
    let i = offset >> 2u;
    if ((offset & 2u) == 0u) { return data[i]; }
    return (data[i] >> 16u) | (data[i + 1u] << 16u);
}

fn reduce_sum(value: f32, lane: u32) -> f32 {
    partial[lane] = value;
    workgroupBarrier();
    for (var stride = 16u; stride > 0u; stride >>= 1u) {
        if (lane < stride) { partial[lane] += partial[lane + stride]; }
        workgroupBarrier();
    }
    return partial[0];
}

fn dot_q8(block: u32, b: u32, base: u32) -> f32 {
    var sum = 0;
    for (var j = 0u; j < 32u; j++) {
        let q = i32(byte_at(block + 2u + j) ^ 128u) - 128;
        sum += q * bitcast<i32>(input[base + b * 32u + j]);
    }
    return (half_at(block) * bitcast<f32>(input[base + shape.x + b])) * f32(sum);
}

fn dot_q8_float(block: u32, b: u32, base: u32) -> f32 {
    let scale = half_at(block);
    var sum = 0.0;
    for (var j = 0u; j < 32u; j++) {
        let q = i32(byte_at(block + 2u + j) ^ 128u) - 128;
        sum += (scale * f32(q)) * bitcast<f32>(input[base + b * 32u + j]);
    }
    return sum;
}

const grid_values = array<i32, 3>(8, 25, 43);

fn dot_iq2(block: u32, b: u32, base: u32) -> f32 {
    var block_sum = 0;
    for (var chunk = 0u; chunk < 8u; chunk++) {
        let codes = word_at(block + 2u + chunk * 8u);
        let packed_signs = word_at(block + 6u + chunk * 8u);
        var chunk_sum = 0;
        for (var g = 0u; g < 4u; g++) {
            let code = (codes >> (8u * g)) & 255u;
            let grid = iq2_grid[code];
            let sign_bits = (packed_signs >> (7u * g)) & 127u;
            let signs = sign_bits | ((countOneBits(sign_bits) & 1u) << 7u);
            for (var j = 0u; j < 8u; j++) {
                let magnitude = grid_values[(grid >> (2u * j)) & 3u];
                let signed = select(magnitude, -magnitude, ((signs >> j) & 1u) != 0u);
                chunk_sum += signed * bitcast<i32>(input[base + b * 256u + chunk * 32u + g * 8u + j]);
            }
        }
        block_sum += (2 * i32(packed_signs >> 28u) + 1) * chunk_sum;
    }
    return (half_at(block) * bitcast<f32>(input[base + shape.x + b])) * f32(block_sum) * 0.125;
}

fn dot_iq2_float(block: u32, b: u32, base: u32) -> f32 {
    let d = half_at(block);
    var sum = 0.0;
    for (var chunk = 0u; chunk < 8u; chunk++) {
        let codes = word_at(block + 2u + chunk * 8u);
        let packed_signs = word_at(block + 6u + chunk * 8u);
        let scale = d * (0.5 + f32(packed_signs >> 28u)) * 0.25;
        for (var g = 0u; g < 4u; g++) {
            let grid = iq2_grid[(codes >> (8u * g)) & 255u];
            let sign_bits = (packed_signs >> (7u * g)) & 127u;
            let signs = sign_bits | ((countOneBits(sign_bits) & 1u) << 7u);
            for (var j = 0u; j < 8u; j++) {
                let magnitude = grid_values[(grid >> (2u * j)) & 3u];
                let signed = select(magnitude, -magnitude, ((signs >> j) & 1u) != 0u);
                sum += (f32(signed) * scale) * bitcast<f32>(input[base + b * 256u + chunk * 32u + g * 8u + j]);
            }
        }
    }
    return sum;
}

fn dot_q2(block: u32, b: u32, base: u32) -> f32 {
    var sum = 0;
    var min_sum = 0;
    for (var j = 0u; j < 256u; j++) {
        let scale = byte_at(block + j / 16u);
        let packed = byte_at(block + 16u + (j / 128u) * 32u + (j % 32u));
        let q = (packed >> (((j & 127u) / 32u) * 2u)) & 3u;
        let activation = bitcast<i32>(input[base + b * 256u + j]);
        sum += i32((scale & 15u) * q) * activation;
        min_sum += i32(scale >> 4u) * activation;
    }
    let d = bitcast<f32>(input[base + shape.x + b]);
    return (d * half_at(block + 80u)) * f32(sum) - (d * half_at(block + 82u)) * f32(min_sum);
}

fn dot_q2_float(block: u32, b: u32, base: u32) -> f32 {
    let d = half_at(block + 80u);
    let dmin = half_at(block + 82u);
    var sum = 0.0;
    for (var j = 0u; j < 256u; j++) {
        let scale = byte_at(block + j / 16u);
        let packed = byte_at(block + 16u + (j / 128u) * 32u + (j % 32u));
        let q = (packed >> (((j & 127u) / 32u) * 2u)) & 3u;
        let w = (d * f32(scale & 15u)) * f32(q) - dmin * f32(scale >> 4u);
        sum += w * bitcast<f32>(input[base + b * 256u + j]);
    }
    return sum;
}

fn dot_q4_q5(block: u32, b: u32, base: u32, wide: bool) -> f32 {
    var sum = 0;
    var min_sum = 0;
    var float_sum = 0.0;
    let float_input = !wide && (shape.w & 2u) != 0u;
    let d_weight = half_at(block);
    let d_minimum = half_at(block + 2u);
    let scales = block + 4u;
    for (var group = 0u; group < 8u; group++) {
        var scale: u32;
        var minimum: u32;
        if (group < 4u) {
            scale = byte_at(scales + group) & 63u;
            minimum = byte_at(scales + group + 4u) & 63u;
        } else {
            let packed = byte_at(scales + group + 4u);
            scale = (packed & 15u) | ((byte_at(scales + group - 4u) >> 6u) << 4u);
            minimum = (packed >> 4u) | ((byte_at(scales + group) >> 6u) << 4u);
        }
        for (var j = 0u; j < 32u; j++) {
            let packed = byte_at(block + select(16u, 48u, wide) + (group >> 1u) * 32u + j);
            var q = (packed >> ((group & 1u) * 4u)) & 15u;
            if (wide) { q |= ((byte_at(block + 16u + j) >> group) & 1u) << 4u; }
            let act = input[base + b * 256u + group * 32u + j];
            if (float_input) {
                float_sum += ((d_weight * f32(scale)) * f32(q) - d_minimum * f32(minimum)) * bitcast<f32>(act);
            } else {
                sum += i32(scale * q) * bitcast<i32>(act);
                min_sum += i32(minimum) * bitcast<i32>(act);
            }
        }
    }
    if (float_input) { return float_sum; }
    let d = bitcast<f32>(input[base + shape.x + b]);
    return (d * d_weight) * f32(sum) - (d * d_minimum) * f32(min_sum);
}

fn dot_q6(block: u32, b: u32, base: u32) -> f32 {
    var sum = 0;
    for (var j = 0u; j < 256u; j++) {
        let part = (j >> 5u) & 3u;
        let byte_index = j & 31u;
        let low = byte_at(block + (j >> 7u) * 64u + (part & 1u) * 32u + byte_index);
        let high = byte_at(block + 128u + (j >> 7u) * 32u + byte_index);
        let q = i32(((low >> ((part >> 1u) * 4u)) & 15u) | (((high >> (part * 2u)) & 3u) << 4u)) - 32;
        let scale = i32(byte_at(block + 192u + (j >> 4u)) ^ 128u) - 128;
        sum += q * scale * bitcast<i32>(input[base + b * 256u + j]);
    }
    return (half_at(block + 208u) * bitcast<f32>(input[base + shape.x + b])) * f32(sum);
}

fn dot_q4_0(block: u32, b: u32, base: u32) -> f32 {
    let d = half_at(block);
    var sum = 0.0;
    for (var j = 0u; j < 32u; j++) {
        let packed = byte_at(block + 2u + (j & 15u));
        let q = i32((packed >> ((j >> 4u) * 4u)) & 15u) - 8;
        sum += (d * f32(q)) * bitcast<f32>(input[base + b * 32u + j]);
    }
    return sum;
}

const mxfp4_values = array<f32, 16>(
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
);

fn dot_mxfp4(block: u32, b: u32, base: u32) -> f32 {
    let e = byte_at(block);
    let scale = bitcast<f32>(select(e << 23u, 0x00400000u, e == 0u));
    var sum = 0.0;
    for (var j = 0u; j < 16u; j++) {
        let q = byte_at(block + 1u + j);
        sum += (scale * mxfp4_values[q & 15u]) * bitcast<f32>(input[base + b * 32u + j]);
        sum += (scale * mxfp4_values[q >> 4u]) * bitcast<f32>(input[base + b * 32u + 16u + j]);
    }
    return sum;
}

fn projection_dot(row: u32, base: u32, lane: u32) -> f32 {
    var total = 0.0;
    if (shape.z == 0u) {
        for (var j = lane; j < shape.x; j += 32u) {
            total += bitcast<f32>(data[(row >> 2u) + j]) * bitcast<f32>(input[base + j]);
        }
    } else if (shape.z == 1u) {
        for (var j = lane; j < shape.x; j += 32u) {
            total += half_at(row + j * 2u) * bitcast<f32>(input[base + j]);
        }
    } else if (shape.z == 30u) {
        for (var j = lane; j < shape.x; j += 32u) {
            total += bf16_at(row + j * 2u) * bitcast<f32>(input[base + j]);
        }
    } else if (shape.z == 2u) {
        for (var b = lane; b < shape.x / 32u; b += 32u) {
            total += dot_q4_0(row + b * 18u, b, base);
        }
    } else if (shape.z == 8u) {
        for (var b = lane; b < shape.x / 32u; b += 32u) {
            if ((shape.w & 1u) != 0u) {
                total += dot_q8_float(row + b * 34u, b, base);
            } else {
                total += dot_q8(row + b * 34u, b, base);
            }
        }
    } else if (shape.z == 39u) {
        for (var b = lane; b < shape.x / 32u; b += 32u) {
            total += dot_mxfp4(row + b * 17u, b, base);
        }
    } else {
        for (var b = lane; b < shape.x / 256u; b += 32u) {
            if (shape.z == 16u) {
                if ((shape.w & 2u) != 0u) {
                    total += dot_iq2_float(row + b * 66u, b, base);
                } else {
                    total += dot_iq2(row + b * 66u, b, base);
                }
            } else if (shape.z == 12u) {
                total += dot_q4_q5(row + b * 144u, b, base, false);
            } else if (shape.z == 13u) {
                total += dot_q4_q5(row + b * 176u, b, base, true);
            } else if (shape.z == 14u) {
                total += dot_q6(row + b * 210u, b, base);
            } else {
                if ((shape.w & 2u) != 0u) {
                    total += dot_q2_float(row + b * 84u, b, base);
                } else {
                    total += dot_q2(row + b * 84u, b, base);
                }
            }
        }
    }
    return reduce_sum(total, lane);
}

@compute @workgroup_size(32)
fn project(@builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>,
    @builtin(local_invocation_index) lane: u32) {
    let value = projection_dot(group.x * shape.y, group.y * (arrayLength(&input) / grid.y), lane);
    if (lane == 0u) { output[group.y * grid.x + group.x] = value; }
}

@compute @workgroup_size(32)
fn expert_project(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let job = expert_span.x + group.y;
    let value = projection_dot(group.x * shape.y, job * shape.x, lane);
    if (lane == 0u) {
        let limit = bitcast<f32>(expert_span.w);
        var projected = value;
        if (limit >= 0.0 && (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u) {
            if (limit > 0.0) { projected = limit * tanh(clamp(value / limit, -20.0, 20.0)); }
            projected = max(projected, 0.0);
            projected *= projected;
        }
        output[job * expert_span.z + expert_span.y + group.x] = projected;
    }
}

@compute @workgroup_size(64)
fn expert_sum(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= shape.x * shape.z) { return; }
    let column = gid.x % shape.x;
    let first = gid.x / shape.x * shape.y * 2u;
    var sum = 0.0;
    for (var i = 0u; i < shape.y; i++) {
        let at = first + i * 2u;
        let value = bitcast<f32>(data[input[at] * shape.x + column]);
        sum += value * bitcast<f32>(input[at + 1u]);
    }
    output[gid.x] = sum;
}

@compute @workgroup_size(128)
fn gemma_geglu(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= arrayLength(&output)) { return; }
    let x = output[i];
    let z = 0.7978845608028654 * (x + 0.044715 * x * x * x);
    output[i] = (0.5 * x * (1.0 + tanh(clamp(z, -20.0, 20.0)))) * bitcast<f32>(data[i]);
}

var<workgroup> weighted: array<f32, 576>;
var<workgroup> peak: f32;
var<workgroup> denominator: f32;
var<workgroup> factors: vec2<f32>;

// The sink has softmax mass but no value vector. Raw and HCA rows share one denominator.
@compute @workgroup_size(32)
fn attend(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let head = group.x * shape.x;
    let has_sink = shape.w == 0u;
    let separate_values = bitcast<f32>(shape.w) < 0.0;
    let kv_heads = select(1u, shape.z, separate_values);
    let kv_head = group.x / (arrayLength(&output) / (shape.x * kv_heads));
    let value_base = select(0u, shape.x * shape.y * kv_heads, separate_values);
    for (var j = lane; j < shape.x; j += 32u) { weighted[j] = 0.0; }
    if (lane == 0u && has_sink) {
        peak = bitcast<f32>(input[shape.z * shape.x + group.x]);
        denominator = 1.0;
    }
    workgroupBarrier();
    let scale = select(abs(bitcast<f32>(shape.w)), inverseSqrt(f32(shape.x)), has_sink);
    for (var r = 0u; r < shape.y; r++) {
        let row = (r * kv_heads + kv_head) * shape.x;
        var dot = 0.0;
        for (var j = lane; j < shape.x; j += 32u) {
            dot += bitcast<f32>(input[head + j]) * bitcast<f32>(data[row + j]);
        }
        let score = scale * reduce_sum(dot, lane);
        if (lane == 0u) {
            if (r == 0u && !has_sink) {
                peak = score;
                denominator = 1.0;
                factors = vec2<f32>(0.0, 1.0);
            } else {
                let next_peak = max(peak, score);
                factors = exp(vec2<f32>(peak, score) - next_peak);
                denominator = denominator * factors.x + factors.y;
                peak = next_peak;
            }
        }
        workgroupBarrier();
        for (var j = lane; j < shape.x; j += 32u) {
            weighted[j] = weighted[j] * factors.x + bitcast<f32>(data[value_base + row + j]) * factors.y;
        }
        workgroupBarrier();
    }
    for (var j = lane; j < shape.x; j += 32u) { output[head + j] = weighted[j] / denominator; }
}

@compute @workgroup_size(32)
fn index_scores(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let key = group.x * shape.x;
    var sum = 0.0;
    for (var h = lane; h < shape.z; h += 32u) {
        var dot = 0.0;
        for (var j = 0u; j < shape.x; j++) {
            dot += bitcast<f32>(data[key + j]) * bitcast<f32>(input[h * shape.x + j]);
        }
        sum += max(0.0, dot) * bitcast<f32>(input[shape.x * shape.z + h]);
    }
    let score = reduce_sum(sum, lane);
    if (lane == 0u) { output[group.x] = score; }
}
