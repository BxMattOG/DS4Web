import assert from "node:assert/strict";
import { Buffer } from "node:buffer";
import test from "node:test";
import { findQ8Tensor, readGguf } from "./gguf.js";

const NAME = "output.weight";

function u32(value) {
  const bytes = Buffer.alloc(4);
  bytes.writeUInt32LE(value);
  return bytes;
}

function u64(value) {
  const bytes = Buffer.alloc(8);
  bytes.writeBigUInt64LE(BigInt(value));
  return bytes;
}

function string(value) {
  const bytes = Buffer.from(value, "utf8");
  return Buffer.concat([u64(bytes.length), bytes]);
}

function header(tensorCount, metadataCount = 0, version = 3) {
  return Buffer.concat([Buffer.from("GGUF"), u32(version), u64(tensorCount), u64(metadataCount)]);
}

function kv(key, type, ...value) {
  return Buffer.concat([string(key), u32(type), ...value]);
}

function tensor(name = NAME, { dims = [32, 1], type = 8, offset = 0 } = {}) {
  return Buffer.concat([string(name), u32(dims.length), ...dims.map(u64), u32(type), u64(offset)]);
}

test("finds Q8_0 at the default 32-byte alignment", async () => {
  const directory = Buffer.concat([header(1), tensor()]);
  const file = new Blob([directory, Buffer.alloc(96 + 34 - directory.length)]);
  assert.deepEqual(await findQ8Tensor(file, NAME), {
    name: NAME, columns: 32, rows: 1, offset: 96, byteLength: 34,
  });
  await assert.rejects(findQ8Tensor(file, "missing.weight"), /missing\.weight.*not found/);
});

test("tokenizer string tables are read in bounded chunks without reading into weights", async () => {
  const tokens = Array.from({ length: 3000 }, (_, i) => "fixture-token-" + i);
  tokens[1200] = "";
  tokens[1250] = "\u03b1".repeat(15_000);
  const directory = Buffer.concat([
    header(1, 1),
    kv("tokenizer.ggml.tokens", 9, u32(8), u64(tokens.length), ...tokens.map(string)),
    tensor(),
  ]);
  const dataOffset = Math.ceil(directory.length / 32) * 32;
  const file = new Blob([directory, Buffer.alloc(dataOffset + 34 - directory.length)]);
  const ranges = [];
  const source = { size: file.size, slice(start, end) {
    ranges.push([start, end]);
    return file.slice(start, end);
  } };
  const { metadata } = await readGguf(source, [{ name: NAME, dims: [32, 1], type: 8, stride: 34 }],
    { "tokenizer.ggml.tokens": { items: "text", limit: 4000 } });
  assert.deepEqual(metadata.get("tokenizer.ggml.tokens"), tokens);
  assert.ok(ranges.length < 64, `too many file reads: ${ranges.length}`);
  assert.ok(ranges.every(([start, end]) => end <= dataOffset && end - start <= 65536));
});

test("rejects tokenizer tables whose length prefixes alone exceed the array limit", async () => {
  const name = "tokenizer.ggml.tokens", count = 32 * 1024 ** 2 / 8 + 1;
  const prefix = new Blob([header(0, 1), kv(name, 9, u32(8), u64(count))]);
  const file = {
    size: prefix.size + count * 8,
    slice(start, end) {
      assert.ok(end <= prefix.size, "oversized table should not read any entries");
      return prefix.slice(start, end);
    },
  };
  await assert.rejects(readGguf(file, [], { [name]: { items: "text", limit: count } }), /exceeds 32 MiB/);
});

test("uses all descriptors before padding and honors general.alignment", async () => {
  const name = "output.\u03b1.weight";
  const directory = Buffer.concat([
    header(2, 1),
    kv("general.alignment", 4, u32(64)),
    tensor(name, { dims: [64, 3], offset: 128 }),
    tensor("blk.0.extra.weight", { dims: [4], type: 0 }),
  ]);
  const file = new Blob([directory, Buffer.alloc(320 + 204 - directory.length)]);
  assert.deepEqual(await findQ8Tensor(file, name), {
    name, columns: 64, rows: 3, offset: 320, byteLength: 204,
  });
});

test("skips large metadata and seeks above 4 GiB without reading weights", async () => {
  const skipped = 2 ** 32 + 8;
  const relativeOffset = 2 ** 33;
  const prefix = Buffer.concat([header(1, 3), kv("large", 9, u32(4), u64(skipped / 4))]);
  const tailStart = prefix.length + skipped;
  const tail = Buffer.concat([
    kv("tokenizer.ggml.tokens", 9, u32(8), u64(9000), Buffer.alloc(8 * 8999), string("last")),
    kv("nested", 9, u32(9), u64(1), u32(8), u64(2), string("a"), string("")),
    tensor(NAME, { offset: relativeOffset }),
  ]);
  const directoryEnd = tailStart + tail.length;
  const offset = Math.ceil(directoryEnd / 32) * 32 + relativeOffset;
  const file = {
    size: offset + 34,
    slice(start, end) {
      assert.ok(Number.isSafeInteger(start) && Number.isSafeInteger(end));
      assert.ok(start >= 0 && end > start && end <= directoryEnd, "read outside directory");
      assert.ok(end - start <= 64 * 1024, "unbounded read");
      assert.ok(end <= prefix.length + 64 * 1024 || start >= tailStart, "did not skip the large array");
      const out = new Uint8Array(end - start);
      for (const [position, bytes] of [[0, prefix], [tailStart, tail]]) {
        const first = Math.max(start, position);
        const last = Math.min(end, position + bytes.length);
        if (first < last) out.set(bytes.subarray(first - position, last - position), first - start);
      }
      return { arrayBuffer: async () => out.buffer };
    },
  };
  assert.deepEqual(await findQ8Tensor(file, NAME), {
    name: NAME, columns: 32, rows: 1, offset, byteLength: 34,
  });
});

test("rejects invalid arguments and invalid or truncated headers", async () => {
  await assert.rejects(findQ8Tensor(null, NAME), /Blob or File/);
  await assert.rejects(findQ8Tensor({ size: 2 ** 53, slice() {} }, NAME), /safe integer size/);
  await assert.rejects(findQ8Tensor(new Blob(), ""), /Tensor name/);
  await assert.rejects(findQ8Tensor(new Blob([Buffer.alloc(24)]), NAME), /GGUF magic/);
  for (const version of [2, 0x0300_0000]) {
    await assert.rejects(findQ8Tensor(new Blob([header(0, 0, version)]), NAME), /little-endian GGUF v3/);
  }
  await assert.rejects(findQ8Tensor(new Blob([header(1).subarray(0, 23)]), NAME), /Truncated GGUF header/);
  await assert.rejects(findQ8Tensor({
    size: 24, slice: () => new Blob([header(1).subarray(0, 23)]),
  }, NAME), /Truncated GGUF read/);
  await assert.rejects(findQ8Tensor(new Blob([header(1n << 53n)]), NAME), /safe integer range/);
});

test("rejects malformed metadata or a truncated descriptor after the match", async () => {
  for (const [record, error] of [
    [kv("general.alignment", 5, u32(32)), /alignment must be a UINT32/],
    [kv("general.alignment", 4, u32(0)), /alignment must be positive/],
    [kv("unknown", 9, u32(99), u64(0)), /metadata array element type 99/],
    [kv("description", 8, u64(300)), /Truncated GGUF metadata string/],
  ]) {
    await assert.rejects(findQ8Tensor(new Blob([header(0, 1), record]), NAME), error);
  }
  const file = new Blob([header(2), tensor(), tensor("other", { dims: [1] }).subarray(0, -1)]);
  await assert.rejects(findQ8Tensor(file, NAME), /Truncated GGUF tensor descriptor/);
});

test("rejects unsupported or invalid requested Q8_0 tensor descriptors", async () => {
  for (const [descriptor, error] of [
    [{ type: 1 }, /Q8_0.*type 1/],
    [{ dims: [32] }, /rank 2/],
    [{ dims: [16, 2] }, /columns a multiple of 32/],
    [{ dims: [32, 0] }, /positive rows and columns/],
    [{ offset: 1 }, /offset.*not aligned/],
    [{ offset: 2 ** 53 - 128 }, /safe integer range/],
    [{ dims: [32, 1n << 52n] }, /safe integer range/],
  ]) {
    const file = new Blob([header(1), tensor(NAME, descriptor), Buffer.alloc(128)]);
    await assert.rejects(findQ8Tensor(file, NAME), error);
  }
});

test("checks the padded data start and the entire requested tensor range", async () => {
  const directory = Buffer.concat([header(1), tensor()]);
  await assert.rejects(findQ8Tensor(new Blob([directory]), NAME), /Truncated GGUF padding/);
  const file = new Blob([directory, Buffer.alloc(96 + 34 - directory.length - 1)]);
  await assert.rejects(findQ8Tensor(file, NAME), /outside the GGUF file/);
});
