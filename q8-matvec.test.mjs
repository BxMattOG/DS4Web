import assert from "node:assert/strict";
import { test } from "node:test";
import { q8Reference, q8TileRows } from "./q8-matvec.js";

test("Q8_0 scalar reference applies signed bytes and the scale in both half-word positions", () => {
    const packed = new Uint8Array(68);
    const view = new DataView(packed.buffer);
    view.setUint16(0, 0x3800, true);  // 0.5
    view.setInt8(2, -128);
    view.setInt8(33, 4);
    view.setUint16(34, 0x4000, true); // 2
    view.setInt8(36, -5);
    view.setInt8(67, 127);
    const input = new Float32Array(64);
    input[0] = 0.5;
    input[31] = 2;
    input[32] = -3;
    input[63] = 0.25;

    assert.equal(q8Reference(packed, input, 1).reference[0], 65.5);
    assert.throws(() => q8Reference(packed.subarray(0, 67), input, 1), /complete rows/);
});

test("tile planner leaves room for 4-byte upload padding and honors dispatch limits", () => {
    const limits = { maxBufferSize: 239, maxStorageBufferBindingSize: 400, maxComputeWorkgroupsPerDimension: 8 };
    assert.equal(q8TileRows(32, limits), 6); // Seven 34-byte rows would need 240 bytes.
    assert.equal(q8TileRows(32, { ...limits, maxComputeWorkgroupsPerDimension: 3 }), 3);
    assert.equal(q8TileRows(32, { ...limits, maxStorageBufferBindingSize: 136 }), 4);
    assert.throws(() => q8TileRows(64, limits), /buffer budget/);
});

test("Q8_0 scalar reference decodes a negative subnormal half scale", () => {
    const packed = new Uint8Array(34);
    const view = new DataView(packed.buffer);
    view.setUint16(0, 0x8001, true);
    view.setInt8(2, -2);
    const input = new Float32Array(32);
    input[0] = 0.25;

    assert.equal(q8Reference(packed, input, 1).reference[0], 2 ** -25);
});
