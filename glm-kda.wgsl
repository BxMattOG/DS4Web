@group(0) @binding(0) var<storage, read> activations: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read_write> result: array<f32>;
@group(0) @binding(3) var<uniform> shape: vec4<u32>;
@group(0) @binding(4) var<storage, read_write> state: array<f32>;

var<workgroup> q: array<f32, 128>;
var<workgroup> k: array<f32, 128>;
var<workgroup> v: array<f32, 128>;
var<workgroup> decay: array<f32, 128>;
var<workgroup> qk_norm: array<vec2<f32>, 128>;
var<workgroup> out_norm: array<f32, 128>;

fn sigmoid(x: f32) -> f32 {
    return 1.0 / (1.0 + exp(-x));
}

fn convolve(which: u32, channel: u32, projection: u32, recurrent_size: u32) -> f32 {
    let start = recurrent_size + which * 3u * projection + channel;
    let coeff = (which * projection + channel) * 4u;
    let fresh = activations[which * projection + channel];
    var sum = 0.0;
    for (var i = 0u; i < 3u; i++) {
        sum = fma(weights[coeff + i], state[start + i * projection], sum);
    }
    sum = fma(weights[coeff + 3u], fresh, sum);
    state[start] = state[start + projection];
    state[start + projection] = state[start + 2u * projection];
    state[start + 2u * projection] = fresh;
    return sum * sigmoid(sum);
}

@compute @workgroup_size(128)
fn step(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let heads = shape.x;
    let width = shape.y;
    let projection = heads * width;
    let channel = group.x * width + lane;
    qk_norm[lane] = vec2<f32>(0.0);
    out_norm[lane] = 0.0;
    if (lane < width) {
        q[lane] = convolve(0u, channel, projection, projection * width);
        k[lane] = convolve(1u, channel, projection, projection * width);
        v[lane] = convolve(2u, channel, projection, projection * width);
        qk_norm[lane] = vec2<f32>(q[lane] * q[lane], k[lane] * k[lane]);
        let gate = activations[3u * projection + channel] + weights[12u * projection + heads + channel];
        let a = weights[12u * projection + group.x];
        decay[lane] = exp(bitcast<f32>(shape.z) * sigmoid(exp(a) * gate));
    }
    workgroupBarrier();
    for (var stride = 64u; stride > 0u; stride >>= 1u) {
        if (lane < stride) { qk_norm[lane] += qk_norm[lane + stride]; }
        workgroupBarrier();
    }
    if (lane < width) {
        q[lane] *= inverseSqrt(qk_norm[0].x + 1e-6) * inverseSqrt(f32(width));
        k[lane] *= inverseSqrt(qk_norm[0].y + 1e-6);
    }
    workgroupBarrier();

    var value = 0.0;
    if (lane < width) {
        let memory = channel * width;
        var prediction = 0.0;
        for (var j = 0u; j < width; j++) {
            let h = state[memory + j] * decay[j];
            state[memory + j] = h;
            prediction = fma(h, k[j], prediction);
        }
        let beta = sigmoid(activations[5u * projection + group.x]);
        let delta = (v[lane] - prediction) * beta;
        for (var j = 0u; j < width; j++) {
            let h = fma(k[j], delta, state[memory + j]);
            state[memory + j] = h;
            value = fma(h, q[j], value);
        }
        out_norm[lane] = value * value;
    }
    workgroupBarrier();
    for (var stride = 64u; stride > 0u; stride >>= 1u) {
        if (lane < stride) { out_norm[lane] += out_norm[lane + stride]; }
        workgroupBarrier();
    }
    if (lane < width) {
        let norm = inverseSqrt(out_norm[0] / f32(width) + bitcast<f32>(shape.w));
        let scale = weights[13u * projection + heads + lane];
        result[channel] = value * norm * scale * sigmoid(activations[4u * projection + channel]);
    }
}
