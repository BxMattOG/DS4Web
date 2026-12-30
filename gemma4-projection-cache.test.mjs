import assert from "node:assert/strict";
import { test } from "node:test";
import { createGemmaProjectionCache } from "./gemma4-projection-cache.js";

function fixture(...limits) {
    const buffers = [], uploads = [];
    const pool = createGemmaProjectionCache({
        createBuffer(options) {
            const buffer = { ...options, destroyed: 0, destroy() { this.destroyed++; } };
            buffers.push(buffer);
            return buffer;
        },
        queue: { writeBuffer(buffer, offset, data) { uploads.push({ buffer, offset, data }); } },
    }, ...limits);
    const plan = { tensor: { type: 2, columns: 32 }, rows: 64, tile: 16, tiles: 4, packed: true, gated: false };
    const take = (batch = 1, props = {}, mode = "single") => pool.take([{ ...plan, ...props }], batch, mode);
    return { pool, take, buffers, uploads };
}

test("only identical packed layouts share scratch and upload immutable tables once", () => {
    const { take, pool, uploads, buffers } = fixture();
    assert.equal(take(1, { packed: false }), null);
    assert.equal(take(1, { tiles: 513 }), null);
    const get = (...args) => {
        const lease = take(...args);
        const buffer = lease.make(16, 64, () => Uint32Array.of(1, 2, 3, 4));
        lease.release(true);
        return buffer;
    };
    const original = get();
    assert.equal(get(1, { tensor: { type: 2, columns: 32 } }), original);
    assert.equal(uploads.length, 1);
    for (const other of [get(2), get(1, { tile: 32 }), get(1, { rows: 56 }), get(1, { gated: true }),
        get(1, { tensor: { type: 8, columns: 32 } }), get(1, {}, "parallel")]) assert.notEqual(other, original);
    pool.close();
    assert.ok(buffers.every((b) => b.destroyed === 1));
});

test("projection bind groups check tile, span table, pipeline, weight and exact subrange", () => {
    const { take, pool } = fixture();
    const pipeline = {}, buffer = {}, slice = { buffer, offset: 0, size: 256 };
    const get = (weight, tile = 0, shader = pipeline, index = 0) => {
        const lease = take();
        const tables = [lease.make(16, 64), lease.make(16, 64)];
        const group = lease.bind(shader, tables[index], tile, weight, () => ({}));
        lease.release(true);
        return group;
    };
    const original = get(slice);
    assert.equal(get({ ...slice }), original);
    assert.notEqual(get(slice, 1), original);
    assert.notEqual(get(slice, 0, pipeline, 1), original);
    assert.equal(get(slice), original);
    let last = original;
    for (const weight of [{ ...slice, size: 128 }, slice, { ...slice, offset: 256 }, slice,
        { ...slice, buffer: {} }, slice, buffer]) {
        const group = get(weight);
        assert.notEqual(group, last);
        last = group;
    }
    assert.equal(get(buffer), last);
    assert.notEqual(get(buffer, 0, {}), last);
    pool.close();
});

test("evict least recently used layouts by count and byte budget, dropping oversized scratch", () => {
    const { take, pool, buffers } = fixture(32, 2);
    function allocate(batch, bytes) {
        const lease = take(batch);
        const buffer = lease.make(bytes, 128);
        lease.release(true);
        return buffer;
    }
    const a = allocate(1, 8), b = allocate(2, 8);
    assert.equal(allocate(1, 8), a);
    const c = allocate(3, 8);
    assert.equal(b.destroyed, 1);
    assert.equal(a.destroyed, 0);
    const d = allocate(4, 28);
    assert.equal(a.destroyed, 1);
    assert.equal(c.destroyed, 1);
    assert.equal(d.destroyed, 0);
    assert.equal(allocate(5, 64).destroyed, 1);
    pool.close();
    assert.ok(buffers.every((b) => b.destroyed === 1));
});

test("staging slots grow across layouts and do not overlap an active or failed projection", () => {
    const { take, buffers, pool } = fixture();
    const first = take(), a = first.stage(16, 136), b = first.stage(16, 136);
    assert.notEqual(a, b);
    assert.equal(take(2), null);
    first.release(true);
    const second = take(2);
    assert.equal(second.stage(8, 136), a);
    assert.notEqual(second.stage(32, 136), b);
    assert.equal(b.destroyed, 1);
    second.make(20, 128);
    second.release(false);
    assert.equal(take(), null);
    pool.close();
    assert.ok(buffers.every((b) => b.destroyed === 1));
});

test("closing during work defers destruction until the lease is released", () => {
    const { take, pool } = fixture();
    const lease = take(), input = lease.make(128, 136);
    pool.close();
    assert.equal(input.destroyed, 0);
    lease.release(true);
    assert.equal(input.destroyed, 1);
    assert.equal(take(), null);
});
