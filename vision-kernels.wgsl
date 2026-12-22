@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<uniform> shape: vec4<u32>;
@group(0) @binding(4) var<storage, read> auxiliary: array<u32>;

fn byte_at(i: u32) -> u32 {
    return (weights[i >> 2u] >> ((i & 3u) * 8u)) & 255u;
}

fn half_at(i: u32) -> f32 {
    return unpack2x16float(weights[i >> 2u])[(i >> 1u) & 1u];
}

fn word_at(i: u32) -> u32 {
    if ((i & 2u) == 0u) { return weights[i >> 2u]; }
    return (weights[i >> 2u] >> 16u) | (weights[(i >> 2u) + 1u] << 16u);
}

const mxfp4 = array<f32, 16>(0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0);
const iq2 = array<f32, 3>(8.0, 25.0, 43.0);

fn weight_at(row: u32, column: u32) -> f32 {
    let start = row * shape.w;
    let j = column % 32u;
    let b = column / 32u;
    switch shape.z {
        case 0u: { return bitcast<f32>(weights[(start >> 2u) + column]); }
        case 1u: { return half_at(start + 2u * column); }
        case 30u: {
            let offset = start + 2u * column;
            return bitcast<f32>((weights[offset >> 2u] << select(16u, 0u, (offset & 2u) != 0u)) & 0xffff0000u);
        }
        case 2u, 3u: {
            let affine = shape.z == 3u;
            let offset = start + b * select(18u, 20u, affine);
            let q = (byte_at(offset + select(2u, 4u, affine) + (j & 15u)) >> ((j >> 4u) * 4u)) & 15u;
            if (affine) { return half_at(offset) * f32(q) + half_at(offset + 2u); }
            return half_at(offset) * f32(i32(q) - 8);
        }
        case 8u: {
            let offset = start + b * 34u;
            return half_at(offset) * f32(i32(byte_at(offset + 2u + j) ^ 128u) - 128);
        }
        case 10u: {
            let i = column % 256u;
            let offset = start + column / 256u * 84u;
            let s = byte_at(offset + i / 16u);
            let q = byte_at(offset + 16u + i / 128u * 32u + j) >> (((i & 127u) / 32u) * 2u);
            return half_at(offset + 80u) * f32((s & 15u) * (q & 3u)) - half_at(offset + 82u) * f32(s >> 4u);
        }
        case 12u: {
            let offset = start + column / 256u * 144u;
            let g = b & 7u;
            var scale: u32;
            var minimum: u32;
            if (g < 4u) {
                scale = byte_at(offset + 4u + g) & 63u;
                minimum = byte_at(offset + 8u + g) & 63u;
            } else {
                let packed = byte_at(offset + 8u + g);
                scale = (packed & 15u) | ((byte_at(offset + g) >> 6u) << 4u);
                minimum = (packed >> 4u) | ((byte_at(offset + 4u + g) >> 6u) << 4u);
            }
            let q = (byte_at(offset + 16u + (g >> 1u) * 32u + j) >> ((g & 1u) * 4u)) & 15u;
            return half_at(offset) * f32(scale * q) - half_at(offset + 2u) * f32(minimum);
        }
        case 16u: {
            let offset = start + column / 256u * 66u;
            let codes = offset + 2u + (b & 7u) * 8u;
            let packed = word_at(codes + 4u);
            let g = j / 8u;
            let signs = (packed >> (7u * g)) & 127u;
            let all_signs = signs | ((countOneBits(signs) & 1u) << 7u);
            let grid = auxiliary[byte_at(codes + g)];
            let mag = iq2[(grid >> (2u * (j & 7u))) & 3u];
            let value = select(mag, -mag, ((all_signs >> (j & 7u)) & 1u) != 0u);
            return half_at(offset) * (0.5 + f32(packed >> 28u)) * 0.25 * value;
        }
        default: { // MXFP4
            let offset = start + b * 17u;
            let e = byte_at(offset);
            let scale = bitcast<f32>(select(e << 23u, 0x00400000u, e == 0u));
            let q = (byte_at(offset + 1u + (j & 15u)) >> ((j >> 4u) * 4u)) & 15u;
            return scale * mxfp4[q];
        }
    }
}

var<workgroup> data_tile: array<array<f32, 8>, 8>;
var<workgroup> weight_tile: array<array<f32, 8>, 8>;

@compute @workgroup_size(8, 8)
fn vision_project(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_id) lane: vec3<u32>) {
    let tokens = arrayLength(&input) / shape.x;
    var sum = 0.0;
    for (var start = 0u; start < shape.x; start += 8u) {
        var a = 0.0;
        var w = 0.0;
        if (id.y < tokens && start + lane.x < shape.x) { a = input[id.y * shape.x + start + lane.x]; }
        if (id.x < shape.y && start + lane.y < shape.x) { w = weight_at(id.x, start + lane.y); }
        data_tile[lane.y][lane.x] = a;
        weight_tile[lane.x][lane.y] = w;
        workgroupBarrier();
        for (var j = 0u; j < 8u; j++) { sum += data_tile[lane.y][j] * weight_tile[lane.x][j]; }
        workgroupBarrier();
    }
    if (id.x < shape.y && id.y < tokens) { output[id.y * shape.y + id.x] = sum; }
}

// One query/head per group. Only 32 key scores are live at a time.
var<workgroup> q: array<f32, 256>;
var<workgroup> probabilities: array<f32, 32>;
var<workgroup> rescale: f32;
var<workgroup> peak: f32;
var<workgroup> total: f32;

@compute @workgroup_size(32)
fn vision_attention(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let width = shape.x;
    let stride = shape.y * width;
    let head = group.y * width;
    let query = group.x * stride + head;
    for (var j = lane; j < width; j += 32u) { q[j] = input[query + j]; }
    if (lane == 0u) {
        peak = -3.402823e38;
        total = 0.0;
    }
    workgroupBarrier();
    var accumulated: array<f32, 8>;
    let scale = inverseSqrt(f32(width));
    for (var base = 0u; base < shape.z; base += 32u) {
        let count = min(32u, shape.z - base);
        if (lane < count) {
            let key = (base + lane) * stride + head;
            var dot = 0.0;
            for (var j = 0u; j < width; j++) { dot += q[j] * bitcast<f32>(weights[key + j]); }
            probabilities[lane] = dot * scale;
        }
        workgroupBarrier();
        if (lane == 0u) {
            let old_peak = peak;
            for (var j = 0u; j < count; j++) { peak = max(peak, probabilities[j]); }
            rescale = exp(old_peak - peak);
            total *= rescale;
            for (var j = 0u; j < count; j++) {
                probabilities[j] = exp(probabilities[j] - peak);
                total += probabilities[j];
            }
        }
        workgroupBarrier();
        for (var j = lane; j < width; j += 32u) {
            var result = accumulated[j / 32u] * rescale;
            for (var key = 0u; key < count; key++) {
                result += probabilities[key] * bitcast<f32>(auxiliary[(base + key) * stride + head + j]);
            }
            accumulated[j / 32u] = result;
        }
        workgroupBarrier();
    }
    for (var j = lane; j < width; j += 32u) { output[query + j] = accumulated[j / 32u] / total; }
}
