struct Shape {
    widths: vec4<u32>,
    counts: vec4<u32>,
}

@group(0) @binding(0) var<storage, read> activations: array<f32>;
@group(0) @binding(1) var<storage, read> scales: array<f32>;
@group(0) @binding(2) var<storage, read_write> result: array<f32>;
@group(0) @binding(3) var<uniform> shape: Shape;
@group(0) @binding(4) var<storage, read_write> state: array<f32>;

@compute @workgroup_size(64)
fn gdp_step(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let q_width = shape.widths.x;
    let v_width = shape.widths.y;
    let householder = shape.widths.z;
    var q_head = group.x / shape.widths.w;
    if (shape.counts.z > 0u) { q_head = group.x % shape.counts.z; }
    let q_dim = shape.counts.x;
    let v_heads = shape.counts.y;
    let q_start = q_head * q_width;
    let keys_base = q_dim + q_head * householder * q_width;
    let values_base = (1u + householder) * q_dim + group.x * householder * v_width;
    let beta_base = v_heads + group.x * householder;
    let decay = scales[group.x];

    // A thread owns a value column, so all Householder updates to that state stay ordered.
    for (var col = lane; col < v_width; col += 64u) {
        let start = (group.x * v_width + col) * q_width;
        for (var i = 0u; i < q_width; i++) {
            state[start + i] *= decay;
        }
        for (var u = 0u; u < householder; u++) {
            let key = keys_base + u * q_width;
            var prediction = 0.0;
            for (var i = 0u; i < q_width; i++) {
                prediction = fma(state[start + i], activations[key + i], prediction);
            }
            let delta = (activations[values_base + u * v_width + col] - prediction) * scales[beta_base + u];
            for (var i = 0u; i < q_width; i++) {
                state[start + i] = fma(activations[key + i], delta, state[start + i]);
            }
        }
        var out = 0.0;
        for (var i = 0u; i < q_width; i++) {
            out = fma(state[start + i], activations[q_start + i], out);
        }
        result[group.x * v_width + col] = out;
    }
}
