// Four adjacent queries share each KV load. Each vec4 component is one query.
// Fused prefill reads a ring and writes normalized output. Paged attention
// reads a contiguous slab and returns the usual peak and mass for each span.
struct Geometry {
    width: u32,
    query_heads: u32,
    kv_heads: u32,
    start: u32,
    page_rows: u32,
    resident: u32,
}
@group(0) @binding(0) var<storage, read> kv: array<u32>;
@group(0) @binding(1) var<storage, read> query: array<u32>;
@group(0) @binding(2) var<storage, read_write> result: array<f32>;
@group(0) @binding(3) var<uniform> shape: Geometry;
override kv_half: bool = false;

var<workgroup> staged: array<vec4<f32>, 512>;
var<workgroup> dots: array<vec4<f32>, 128>;
var<workgroup> span: vec2<u32>;
var<workgroup> low: vec4<u32>;
var<workgroup> high: vec4<u32>;
var<workgroup> peak: vec4<f32>;
var<workgroup> mass: vec4<f32>;
var<workgroup> rescale: array<vec4<f32>, 4>;
var<workgroup> weight: array<vec4<f32>, 4>;

fn component(index: u32) -> f32 {
    if (kv_half) { return unpack2x16float(kv[index / 2u])[index % 2u]; }
    return bitcast<f32>(kv[index]);
}

fn slot(position: u32, rows: u32) -> u32 {
    let offset = position - shape.start;
    // The entire fused span fits inside one ring, possibly crossing its end.
    return select(offset, offset - rows, offset >= rows);
}

fn finish_dot(base: u32) -> vec4<f32> {
    let even = (dots[base] + dots[base + 4u]) + (dots[base + 2u] + dots[base + 6u]);
    let odd = (dots[base + 1u] + dots[base + 5u]) + (dots[base + 3u] + dots[base + 7u]);
    return even + odd;
}

fn advance(pos: u32, key: u32) {
    // Update in chronological order. Each query starts independently, even
    // inside a tile. Masked keys leave both the mass and numerator unchanged.
    let first = vec4<u32>(pos) == low;
    let valid = select(vec4<bool>(false), vec4<u32>(pos) < high, vec4<u32>(pos) >= low);
    let score = finish_dot(key * 32u);
    let next = select(peak, select(max(peak, score), score, first), valid);
    let a = select(exp(select(peak - next, vec4<f32>(0.0), first)), vec4<f32>(0.0), first);
    let b = select(vec4<f32>(0.0), exp(select(vec4<f32>(0.0), score - next, valid)), valid);
    rescale[key] = a;
    weight[key] = b;
    mass = mass * a + b;
    peak = next;
}

@compute @workgroup_size(128)
fn gemma_attend_four(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let width = shape.width;
    let stride = width * shape.kv_heads * 2u;
    let rows = arrayLength(&kv) * select(1u, 2u, kv_half) / stride;
    let q_stride = width * shape.query_heads + 2u;
    let batch = arrayLength(&query) / q_stride;
    let token = group.y * 4u;
    let count = min(4u, batch - token);
    let kv_head = group.x / (shape.query_heads / shape.kv_heads) * width;
    let resident = shape.resident != 0u;

    if (lane == 0u) {
        var start = 0xffffffffu;
        var end = 0u;
        for (var j = 0u; j < count; j++) {
            let at = (token + j + 1u) * q_stride - 2u;
            var a = query[at];
            var b = query[at + 1u];
            if (!resident) {
                a = max(a, shape.start);
                b = min(b, shape.start + rows);
                if (shape.page_rows != 0u) {
                    let page = (shape.start / shape.page_rows + group.z) * shape.page_rows;
                    a = max(a, page);
                    b = min(b, page + shape.page_rows);
                }
            }
            low[j] = a;
            high[j] = b;
            if (a < b) {
                start = min(start, a);
                end = max(end, b);
            }
        }
        span = vec2<u32>(start, end);
    }
    let visible = workgroupUniformLoad(&span);
    if (visible.x >= visible.y) { return; }
    for (var i = lane; i < width; i += 128u) {
        let q = token * q_stride + group.x * width + i;
        var values = vec4<f32>(0.0);
        for (var j = 0u; j < count; j++) {
            values[j] = bitcast<f32>(query[q + j * q_stride]);
        }
        staged[i] = values;
    }
    workgroupBarrier();

    // Four 32-lane dot products. Preserve the FP32 reduction tree of
    // gemma_attend_prefill with two barriers before lane zero finishes it.
    let part = lane % 32u;
    let key = lane / 32u;
    var sums: array<vec4<f32>, 4>;
    for (var pos = visible.x; pos < visible.y; pos += 4u) {
        let keys = min(4u, visible.y - pos);
        if (key < keys) {
            let at = slot(pos + key, rows) * stride + kv_head;
            var dot = vec4<f32>(0.0);
            for (var i = part; i < width; i += 32u) {
                dot += staged[i] * component(at + i);
            }
            dots[lane] = dot;
        }
        workgroupBarrier();
        if (part < 8u && key < keys) {
            dots[lane] = (dots[lane] + dots[lane + 16u]) + (dots[lane + 8u] + dots[lane + 24u]);
        }
        workgroupBarrier();
        if (lane == 0u) {
            for (var r = 0u; r < keys; r++) { advance(pos + r, r); }
        }
        workgroupBarrier();
        for (var i = lane; i < width; i += 128u) {
            var sum = sums[i / 128u];
            for (var r = 0u; r < keys; r++) {
                let v = slot(pos + r, rows) * stride + width * shape.kv_heads + kv_head + i;
                sum = sum * rescale[r] + weight[r] * component(v);
            }
            sums[i / 128u] = sum;
        }
        workgroupBarrier();
    }
    for (var j = 0u; j < count; j++) {
        if (low[j] >= high[j]) { continue; }
        let head = (group.z * batch + token + j) * shape.query_heads + group.x;
        let dst = head * select(width + 2u, width, resident);
        for (var i = lane; i < width; i += 128u) {
            let v = sums[i / 128u][j];
            result[dst + i] = select(v, v / mass[j], resident);
        }
        if (!resident && lane == 0u) {
            result[dst + width] = peak[j];
            result[dst + width + 1u] = mass[j];
        }
    }
}
