import assert from "node:assert/strict";
import { test } from "node:test";
import { makeFlashFixture } from "./flash-fixture.js";
import { decodeFlashHca } from "./flash-layer.js";
import { loadFlashQ2Layer3 } from "./flash-weights.js";

test("block 3 reads the requested expert rows from the packed GGUF", async () => {
    const { file, layouts, tensors, shape } = makeFlashFixture();
    const reads = [];
    const weights = await loadFlashQ2Layer3({
        size: file.size,
        slice(start, end) {
            reads.push(end - start);
            return file.slice(start, end);
        },
    }, shape);
    const before = reads.length;
    const id = "ffn_gate_exps";
    const index = layouts.findIndex((spec) => spec.id === id);
    const stride = layouts[index].stride;
    const row = 3 * shape.hidden;
    assert.deepEqual(await weights.tensor(id).readRows(row, 2), tensors[index].slice(row * stride, (row + 2) * stride));
    assert.deepEqual(reads.slice(before), [2 * stride]);
    await assert.rejects(weights.tensor(id).readRows(shape.hidden * shape.experts - 1, 2), /Invalid row range/);
});

test("the loader rejects a GGUF whose block 3 shapes do not match the checkpoint", async () => {
    const { file } = makeFlashFixture();
    await assert.rejects(loadFlashQ2Layer3(file), /blk\.3\.hc_attn_fn\.weight.*16384 x 24/);
});

test("a failed decode at the compression boundary does not advance either cache", async () => {
    const { file, shape, state, inputs } = makeFlashFixture();
    const weights = await loadFlashQ2Layer3(file, shape);
    const before = structuredClone(state);
    const kernels = {
        matvec: (tensor, _input, _start, count = tensor.rows) => new Float32Array(count),
        attention: () => { throw new Error("GPU device lost"); },
    };
    await assert.rejects(decodeFlashHca(kernels, weights, state, inputs[0], shape), /GPU device lost/);
    assert.deepEqual(state, before);
});
