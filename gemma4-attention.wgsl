@group(0) @binding(0) var<storage, read> kv: array<u32>;
@group(0) @binding(1) var<storage, read> query: array<u32>;
@group(0) @binding(2) var<storage, read_write> result: array<f32>;
@group(0) @binding(3) var<uniform> shape: vec4<u32>; // head width, query heads, KV heads, page start

var<workgroup> partial: array<f32, 32>;
var<workgroup> weighted: array<f32, 512>;
var<workgroup> span: vec2<u32>;
var<workgroup> factors: vec2<f32>;
var<workgroup> peak: f32;
var<workgroup> mass: f32;

override attention_tile_rows: u32 = 32u;
override kv_half: bool = false;

// Keep the addressing and all attention arithmetic in logical FP32 components.
fn kv_value(index: u32) -> f32 {
    if (kv_half) { return unpack2x16float(kv[index / 2u])[index % 2u]; }
    return bitcast<f32>(kv[index]);
}

fn page_span(group: vec3<u32>, q_row: u32, rows: u32, ring: bool, tiled: bool, page_rows: u32) -> vec2<u32> {
    var first = query[q_row + shape.x * shape.y];
    var end = query[q_row + shape.x * shape.y + 1u];
    if (!ring) {
        first = max(shape.w, first);
        end = min(shape.w + rows, end);
        if (page_rows > 0u) {
            let page = (shape.w / page_rows + group.z) * page_rows;
            first = max(first, page);
            end = min(end, page + page_rows);
        }
    }
    if (tiled) {
        first += group.y * attention_tile_rows;
        end = min(end, first + attention_tile_rows);
    }
    return vec2<u32>(first, end);
}

fn softmax_step(score: f32, first: bool) -> vec2<f32> {
    if (first) {
        peak = score;
        mass = 1.0;
        return vec2<f32>(0.0, 1.0);
    }
    let next_peak = max(peak, score);
    let scales = exp(vec2<f32>(peak, score) - next_peak);
    mass = mass * scales.x + scales.y;
    peak = next_peak;
    return scales;
}

fn attend_page(group: vec3<u32>, lane: u32, normalized: bool, ring: bool, tiled: bool, query_rows: u32, page_rows: u32) {
    let width = shape.x;
    let stride = width * shape.z * 2u;
    let rows = arrayLength(&kv) * select(1u, 2u, kv_half) / stride;
    let q_row = select(group.y, 0u, tiled) * (width * shape.y + 2u);
    let q_head = q_row + group.x * width;
    let kv_head = group.x / (shape.y / shape.z) * width;
    let out = ((group.z * query_rows + group.y) * shape.y + group.x) * select(width + 2u, width, normalized);
    if (lane == 0u) { span = page_span(group, q_row, rows, ring, tiled, page_rows); }
    let visible = workgroupUniformLoad(&span);
    if (visible.x >= visible.y) { return; }
    for (var i = lane; i < width; i += 32u) { weighted[i] = 0.0; }
    workgroupBarrier();
    var row = visible.x - shape.w;
    if (ring) { row %= rows; }
    for (var pos = visible.x; pos < visible.y; pos++) {
        let key = row * stride + kv_head;
        var dot = 0.0;
        for (var i = lane; i < width; i += 32u) {
            dot += bitcast<f32>(query[q_head + i]) * kv_value(key + i);
        }
        partial[lane] = dot;
        workgroupBarrier();
        for (var size = 16u; size > 0u; size >>= 1u) {
            if (lane < size) { partial[lane] += partial[lane + size]; }
            workgroupBarrier();
        }
        // Gemma Q/K have no 1/sqrt(d) score scaling.
        if (lane == 0u) { factors = softmax_step(partial[0], pos == visible.x); }
        workgroupBarrier();
        row++;
        if (ring && row == rows) { row = 0u; }
        let value = key + width * shape.z;
        for (var i = lane; i < width; i += 32u) {
            weighted[i] = weighted[i] * factors.x + factors.y * kv_value(value + i);
        }
        workgroupBarrier();
    }
    for (var i = lane; i < width; i += 32u) {
        result[out + i] = select(weighted[i], weighted[i] / mass, normalized);
    }
    if (!normalized && lane == 0u) {
        result[out + width] = peak;
        result[out + width + 1u] = mass;
    }
}

@compute @workgroup_size(32)
fn gemma_attend(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    attend_page(group, lane, false, false, false, 0u, 0u);
}

override attention_page_rows: u32;

@compute @workgroup_size(32)
fn gemma_attend_batch(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32,
    @builtin(num_workgroups) grid: vec3<u32>) {
    attend_page(group, lane, false, false, false, grid.y, attention_page_rows);
}

var<workgroup> row_dots: array<f32, 128>;
var<workgroup> row_scales: array<vec2<f32>, 4>;

fn attend_prefill(group: vec3<u32>, lane: u32, query_rows: u32, page_rows: u32, normalized: bool) {
    let width = shape.x;
    let stride = width * shape.z * 2u;
    let q_row = group.y * (width * shape.y + 2u);
    let q_head = q_row + group.x * width;
    let kv_head = group.x / (shape.y / shape.z) * width;
    // Fused prefill supplies the exact causal span. Its sliding KV can wrap
    // once inside the batch, including inside a group of four adjacent keys.
    let rows = arrayLength(&kv) * select(1u, 2u, kv_half) / stride;
    if (lane == 0u) { span = page_span(group, q_row, rows, normalized, false, page_rows); }
    let visible = workgroupUniformLoad(&span);
    if (visible.x >= visible.y) { return; }
    for (var i = lane; i < width; i += 128u) { weighted[i] = 0.0; }
    workgroupBarrier();

    let part = lane % 32u;
    let row = lane / 32u;
    for (var first = visible.x; first < visible.y; first += 4u) {
        let count = min(4u, visible.y - first);
        var slot = first + row - shape.w;
        if (normalized && slot >= rows) { slot -= rows; }
        let key = slot * stride + kv_head;
        var dot = 0.0;
        if (row < count) {
            for (var i = part; i < width; i += 32u) {
                dot += bitcast<f32>(query[q_head + i]) * kv_value(key + i);
            }
        }
        row_dots[lane] = dot;
        workgroupBarrier();
        for (var size = 16u; size > 0u; size >>= 1u) {
            if (part < size) { row_dots[lane] += row_dots[lane + size]; }
            workgroupBarrier();
        }
        if (lane == 0u) {
            for (var r = 0u; r < count; r++) {
                row_scales[r] = softmax_step(row_dots[r * 32u], first + r == visible.x);
            }
        }
        workgroupBarrier();
        for (var i = lane; i < width; i += 128u) {
            var value = (first - shape.w) * stride + kv_head + width * shape.z + i;
            var sum = weighted[i];
            // Apply the original ordered FP32 recurrence after scoring the rows in parallel.
            for (var r = 0u; r < count; r++) {
                let scales = row_scales[r];
                if (normalized && value >= rows * stride) { value -= rows * stride; }
                sum = sum * scales.x + scales.y * kv_value(value);
                value += stride;
            }
            weighted[i] = sum;
        }
        workgroupBarrier();
    }
    let out = ((group.z * query_rows + group.y) * shape.y + group.x) * select(width + 2u, width, normalized);
    for (var i = lane; i < width; i += 128u) {
        result[out + i] = select(weighted[i], weighted[i] / mass, normalized);
    }
    if (!normalized && lane == 0u) {
        result[out + width] = peak;
        result[out + width + 1u] = mass;
    }
}

@compute @workgroup_size(128)
fn gemma_attend_prefill(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32,
    @builtin(num_workgroups) grid: vec3<u32>) {
    attend_prefill(group, lane, grid.y, attention_page_rows, false);
}

@compute @workgroup_size(128)
fn gemma_attend_prefill_resident(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    attend_prefill(group, lane, 0u, 0u, true);
}

@compute @workgroup_size(32)
fn gemma_attend_resident(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    attend_page(group, lane, true, true, false, 0u, 0u);
}

@compute @workgroup_size(32)
fn gemma_attend_ring_tiles(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    attend_page(group, lane, false, true, true, 0u, 0u);
}

@compute @workgroup_size(32)
fn gemma_attend_page_tiles(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    attend_page(group, lane, false, false, true, 0u, 0u);
}

@group(0) @binding(4) var<storage, read> summaries: array<f32>;
@group(0) @binding(5) var<uniform> geometry: vec4<u32>; // width, query heads, page rows, summary stride

fn merge_summaries(group: vec3<u32>, lane: u32, rows: u32) {
    let width = geometry.x;
    let first = query[width * geometry.y];
    let end = query[width * geometry.y + 1u];
    let tiles = (end - first + rows - 1u) / rows;
    let per_page = geometry.z / rows;
    let head = group.x * (width + 2u);
    for (var i = lane; i < width; i += 32u) { weighted[i] = 0.0; }
    workgroupBarrier();
    for (var tile = 0u; tile < tiles; tile++) {
        let at = (tile / per_page) * geometry.w + (tile % per_page) * geometry.y * (width + 2u) + head;
        if (lane == 0u) {
            let page_peak = summaries[at + width];
            let page_mass = summaries[at + width + 1u];
            if (tile == 0u) {
                peak = page_peak;
                mass = page_mass;
                factors = vec2<f32>(0.0, 1.0);
            } else {
                let next_peak = max(peak, page_peak);
                factors = exp(vec2<f32>(peak, page_peak) - next_peak);
                mass = mass * factors.x + page_mass * factors.y;
                peak = next_peak;
            }
        }
        workgroupBarrier();
        for (var i = lane; i < width; i += 32u) {
            weighted[i] = weighted[i] * factors.x + summaries[at + i] * factors.y;
        }
        workgroupBarrier();
    }
    for (var i = lane; i < width; i += 32u) {
        result[group.x * width + i] = weighted[i] / mass;
    }
}

@compute @workgroup_size(32)
fn gemma_merge_pages(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    merge_summaries(group, lane, geometry.z);
}

@compute @workgroup_size(32)
fn gemma_merge_tiles(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    merge_summaries(group, lane, attention_tile_rows);
}
