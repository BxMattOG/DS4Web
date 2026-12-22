// Regenerate the model-free browser oracle using scalar routines from native DS4.
import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, rmdirSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { makeFlashFixture } from "./flash-fixture.js";
import { windowRows } from "./flash-layer.js";

const source = readFileSync(new URL("../ds4.c", import.meta.url), "utf8");
const { shape, layouts, tensors, state, inputs } = makeFlashFixture();
const types = [...source.matchAll(/^typedef struct \{[^{}]*\}\s+(block_(?:q2_K|q8_K|iq2_xxs));/gm)];
const extract = (pattern, name) => {
    const code = source.match(pattern)?.[0];
    if (!code) throw new Error(`Cannot find the native DS4 definition of ${name}.`);
    return code;
};
if (types.length !== 3) throw new Error("Cannot find all three native DS4 quantization block layouts.");
const primitives = [
    ...types.map(([definition]) => definition),
    ...["kmask_iq2xs", "ksigns_iq2xs", "iq2xxs_grid"].map((name) =>
        extract(new RegExp(`^static const \\w+ ${name}\\[[^\\]]+\\] = \\{[^}]+\\};`, "m"), name)),
    "static int8_t iq2xxs_signed_grid[256][128][8];\nstatic int8_t iq2xxs_signs[128][8];",
    ...[
        "iq2xxs_signed_grid_init", "f16_to_f32", "f32_to_f16", "f16_round_inplace_cpu",
        "dsv4_e4m3fn_value_cpu", "dsv4_e4m3fn_dequant_cpu", "dsv4_fp8_kv_quantize_row_inplace_cpu",
        "dot_iq2_pair_16", "dot_q2_16", "ds4_quantize_row_q8_K",
        "ds4_vec_dot_q2_K_q8_K", "ds4_vec_dot_iq2_xxs_q8_K",
        "dot_i8_32", "dot_q8_0_row", "quantize_q8_0_activation", "dot_f16_row",
        "rms_norm_no_weight", "rms_norm_weight", "head_rms_norm_inplace",
        "hc_split_sinkhorn_one", "hc_weighted_sum_one", "hc_post_one",
        "rope_yarn_ramp", "rope_yarn_corr_dim", "rope_yarn_corr_dims", "rope_tail_ext_inplace",
        "layer_rope_freq_base", "layer_rope_freq_scale", "rope_tail_layer_inplace",
        "compressor_pool_decode_state", "dot_f32", "axpy_f32", "scale_f32",
        "layer_attention_mixed_one_decode_scratch", "sigmoid_stable", "silu", "swiglu",
        "softplus_stable", "topk_desc", "layer_topk_selected_experts_from_probs",
    ].map((name) => extract(new RegExp(`^static [^\\n;]+\\b${name}\\([^;{]*\\)\\s*\\{[\\s\\S]*?^\\}`, "m"), name)),
].join("\n\n");

const definitions = Object.entries({ ...shape, window: windowRows }).map(([name, value]) =>
    `#define ${name.replace(/[A-Z]/g, (c) => "_" + c).toUpperCase()} ${value}`);
const tensorRows = layouts.map(({ type, dims, stride }, i) => `{ ${type}, ${dims[0]}, ${stride}, ${tensors[i].length}, NULL }`);
const layout = [
    ...definitions,
    `enum { ${layouts.map(({ id }) => id).join(", ")} };`,
    "typedef struct { int type, columns, stride; size_t size; unsigned char *data; } fixture_tensor;",
    `static fixture_tensor tensors[] = { ${tensorRows.join(", ")} };`,
].join("\n");

const dir = mkdtempSync(join(tmpdir(), "ds4-flash-reference-"));
const headers = ["flash-reference-layout.h", "flash-reference-primitives.h"].map((name) => join(dir, name));
const exe = join(dir, process.platform === "win32" ? "reference.exe" : "reference");
let actual;
try {
    writeFileSync(headers[0], layout);
    writeFileSync(headers[1], primitives);
    const cc = process.env.CC || (process.platform === "win32" ? "gcc" : "cc");
    const build = spawnSync(cc, ["-std=c99", "-O2", "-ffp-contract=off", "-I", dir,
        fileURLToPath(new URL("./flash-reference.c", import.meta.url)), "-lm", "-o", exe]);
    if (build.error) throw build.error;
    if (build.status !== 0) throw new Error(build.stderr.toString());
    const input = Buffer.concat([
        ...tensors, ...state.raw, ...state.pendingKV, ...state.pendingScores, ...inputs,
    ].map((v) => Buffer.from(v.buffer, v.byteOffset, v.byteLength)));
    const run = spawnSync(exe, { input });
    if (run.error) throw run.error;
    if (run.status !== 0) throw new Error(run.stderr.toString());
    actual = run.stdout;
} finally {
    for (const file of [exe, ...headers]) rmSync(file, { force: true });
    rmdirSync(dir);
}

let offset = 0;
function next(count) {
    const data = actual.subarray(offset, offset + count * 4);
    if (data.length !== count * 4) throw new Error("Incomplete native reference output.");
    offset += data.length;
    return data;
}
const steps = inputs.map(() => {
    const expertIds = next(shape.selected);
    return {
        selected: Array.from({ length: shape.selected }, (_, i) => expertIds.readInt32LE(i * 4)),
        weights: next(shape.selected).toString("base64"),
        raw: next(shape.width).toString("base64"),
        compressed: next(shape.width).toString("base64"),
        output: next(4 * shape.embedding).toString("base64"),
    };
});
if (offset !== actual.length) throw new Error("Unexpected extra native reference output.");
const json = JSON.stringify({ steps }, null, 2) + "\n";
if (process.argv.includes("--write")) writeFileSync(new URL("./flash-reference.json", import.meta.url), json);
else process.stdout.write(json);
