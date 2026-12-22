const CHUNK_BYTES = 64 * 1024;
const ARRAY_BYTES = 32 * 1024 ** 2;
const MAX_SAFE = Number.MAX_SAFE_INTEGER;
const GGUF_MAGIC = 0x46554747;
const Q8_0 = 8;
const Q8_BLOCK_VALUES = 32n;
const Q8_BLOCK_BYTES = 34n;

const UINT32 = 4;
const STRING = 8;
const ARRAY = 9;
const SCALAR_BYTES = [1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8];
const encoder = new TextEncoder();
const decoder = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true });
const ALIGNMENT_KEY = encoder.encode("general.alignment");

class DirectoryReader {
  constructor(file, size) {
    this.file = file;
    this.size = size;
    this.pos = 0;
    this.readAheadEnd = 0;
    this.chunkStart = 0;
    this.chunk = null;
  }

  checkedEnd(length, field) {
    if (length > MAX_SAFE - this.pos) {
      throw new RangeError(`GGUF ${field} at byte ${this.pos} exceeds the safe integer range`);
    }
    if (length > this.size - this.pos) {
      throw new Error(`Truncated GGUF ${field} at byte ${this.pos}`);
    }
    return this.pos + Number(length);
  }

  // Read ahead to a lower bound on the directory end, never into weights.
  reserve(length, field) {
    const end = this.checkedEnd(length, field);
    this.readAheadEnd = Math.max(end, this.readAheadEnd);
    return end;
  }

  skip(length, field) {
    this.pos = this.checkedEnd(length, field);
  }

  async read(length, field) {
    const start = this.pos;
    const end = this.reserve(length, field);
    if (!this.chunk || end - this.chunkStart > this.chunk.byteLength) {
      const chunkEnd = start + Math.min(CHUNK_BYTES, this.readAheadEnd - start);
      let chunk;
      try {
        chunk = new DataView(await this.file.slice(start, chunkEnd).arrayBuffer());
      } catch (cause) {
        throw new Error(`Could not read GGUF ${field} at byte ${start}`, { cause });
      }
      if (chunk.byteLength !== chunkEnd - start) {
        throw new Error(`Truncated GGUF read at byte ${start} (${field})`);
      }
      this.chunkStart = start;
      this.chunk = chunk;
    }
    this.pos = end;
    return start - this.chunkStart;
  }

  async u32(field) {
    const i = await this.read(4, field);
    return this.chunk.getUint32(i, true);
  }

  async u64(field) {
    const i = await this.read(8, field);
    return this.chunk.getBigUint64(i, true);
  }

  async stringMatches(expected, field) {
    const length = await this.u64(`${field} length`);
    if (length === 0n) throw new Error(`Empty GGUF ${field} at byte ${this.pos - 8}`);
    if (length !== BigInt(expected.length)) {
      this.skip(length, field);
      return false;
    }

    const end = this.reserve(length, field);
    for (let i = 0; i < expected.length;) {
      const count = Math.min(expected.length - i, CHUNK_BYTES);
      const start = await this.read(count, field);
      for (let j = 0; j < count; j++) {
        if (this.chunk.getUint8(start + j) !== expected[i + j]) {
          this.pos = end;
          return false;
        }
      }
      i += count;
    }
    return true;
  }

  async shortName(limit) {
    return this.text(limit, "tensor name", true);
  }

  async text(limit, field, skipLong = false) {
    const length = await this.u64(`${field} length`);
    if (length === 0n) {
      if (skipLong) throw new Error(`Empty GGUF ${field} at byte ${this.pos - 8}`);
      return "";
    }
    if (length > limit) {
      if (skipLong) {
        this.skip(length, field);
        return null;
      }
      throw new RangeError(`GGUF ${field} exceeds ${limit} bytes`);
    }
    const count = Number(length);
    const offset = await this.read(count, field);
    return decoder.decode(new Uint8Array(this.chunk.buffer, offset, count));
  }

  async stringTable(count, field) {
    const first = this.pos, result = [];
    if (count * 8 > ARRAY_BYTES) throw new Error(`GGUF ${field} exceeds 32 MiB`);
    while (result.length < count) {
      this.reserve((count - result.length) * 8, field);
      const view = this.chunk, base = this.chunkStart;
      const end = base + (view?.byteLength ?? 0);
      // Consume complete entries before awaiting the next directory chunk.
      while (result.length < count && this.pos + 8 <= end) {
        const offset = this.pos - base;
        const bytes = view.getUint32(offset, true);
        if (view.getUint32(offset + 4, true) !== 0 || bytes > CHUNK_BYTES) {
          throw new RangeError(`GGUF ${field} exceeds ${CHUNK_BYTES} bytes`);
        }
        const next = this.pos + 8 + bytes;
        if (next - first > ARRAY_BYTES) throw new Error(`GGUF ${field} exceeds 32 MiB`);
        if (next > end) break;
        result.push(decoder.decode(new Uint8Array(view.buffer, view.byteOffset + offset + 8, bytes)));
        this.pos = next;
      }
      if (result.length < count) {
        result.push(await this.text(CHUNK_BYTES, field));
        if (this.pos - first > ARRAY_BYTES) throw new Error(`GGUF ${field} exceeds 32 MiB`);
      }
    }
    return result;
  }
}

async function skipMetadataValue(reader, type, depth = 0) {
  if (depth > 8) throw new Error("GGUF metadata array nesting exceeds DS4's limit of 8");

  const width = SCALAR_BYTES[type];
  if (width) {
    reader.skip(width, "metadata value");
  } else if (type === STRING) {
    reader.skip(await reader.u64("metadata string length"), "metadata string");
  } else if (type === ARRAY) {
    const itemType = await reader.u32("metadata array element type");
    const count = await reader.u64("metadata array length");
    const itemWidth = SCALAR_BYTES[itemType];
    if (itemWidth) {
      reader.skip(count * BigInt(itemWidth), "metadata array");
      return;
    }
    if (itemType !== STRING && itemType !== ARRAY) {
      throw new Error(`Unknown GGUF metadata array element type ${itemType}`);
    }
    // Variable-width entries have at least a string length or an array header.
    const minItemBytes = itemType === STRING ? 8n : 12n;
    for (let remaining = count; remaining > 0n; remaining--) {
      reader.reserve(remaining * minItemBytes, "metadata array");
      await skipMetadataValue(reader, itemType, depth + 1);
    }
  } else {
    throw new Error(`Unknown GGUF metadata type ${type} at byte ${reader.pos - 4}`);
  }
}

async function readMetadata(reader, type, spec, name) {
  if (spec === "text" && type === STRING) return reader.text(CHUNK_BYTES, name);
  if (spec === "boolean" && type === 7) {
    const offset = await reader.read(1, name);
    const value = reader.chunk.getUint8(offset);
    if (value <= 1) return Boolean(value);
  }
  if (spec === "float" && type === 6) {
    const offset = await reader.read(4, name);
    const value = reader.chunk.getFloat32(offset, true);
    if (!Number.isFinite(value)) throw new Error(`Nonfinite GGUF metadata value for ${name}`);
    return value;
  }
  if (spec === "integer") {
    if (type === 4 || type === 5) {
      const value = await reader.u32(name);
      if (type !== 5 || value <= 0x7fffffff) return value;
    }
    if (type === 10 || type === 11) {
      const value = await reader.u64(name);
      if (value <= MAX_SAFE) return Number(value);
    }
  }
  if (typeof spec === "object" && type === ARRAY) {
    const item = await reader.u32(`${name} element type`);
    const count = await reader.u64(`${name} length`);
    if (count > spec.limit) throw new Error(`GGUF ${name} exceeds ${spec.limit} entries`);
    const strings = spec.items === "text";
    const booleans = spec.items === "boolean";
    const wide = spec.items === "wide-integer";
    const uint64 = spec.items === "uint64" || (wide && (item === 10 || item === 11));
    if (strings ? item !== STRING : booleans ? item !== 7 : uint64 ? item !== 10 && !wide : item !== 4 && item !== 5) {
      throw new Error(`Unexpected GGUF element type for ${name}`);
    }
    if (strings) return reader.stringTable(Number(count), name);
    const first = reader.pos;
    reader.reserve(count * (uint64 ? 8n : booleans ? 1n : 4n), name);
    const result = [];
    for (let i = 0; i < Number(count); i++) {
      const value = booleans ? await readMetadata(reader, item, "boolean", name) :
        uint64 ? await reader.u64(name) : await reader.u32(name);
      if (!wide && item === 5 && value > 0x7fffffff) throw new Error(`Negative GGUF ${name} value`);
      if (reader.pos - first > ARRAY_BYTES) throw new Error(`GGUF ${name} exceeds 32 MiB`);
      result.push(wide ? BigInt(value) : value);
    }
    return result;
  }
  throw new Error(`Invalid GGUF metadata type or value for ${name}`);
}

async function readHeader(file, metadataSpec) {
  const size = file?.size;
  if (!Number.isSafeInteger(size) || size < 0 || typeof file?.slice !== "function") {
    throw new TypeError("Expected a Blob or File with a nonnegative safe integer size in bytes");
  }
  const reader = new DirectoryReader(file, size);
  reader.reserve(24, "header");
  if (await reader.u32("magic") !== GGUF_MAGIC) {
    throw new Error("Invalid GGUF magic; select a little-endian GGUF v3 file");
  }
  const version = await reader.u32("version");
  if (version !== 3) throw new Error(`Expected little-endian GGUF v3 (version field: ${version})`);
  const tensorCount = await reader.u64("tensor count");
  const metadataCount = await reader.u64("metadata count");

  // A metadata record has a key length, type and value. A descriptor has a
  // name length, rank, at least one dimension, type and relative offset.
  const minTensorBytes = 32n;
  let alignment = 32n;
  let hasAlignment = false;
  const metadata = new Map();
  const keyLimit = metadataSpec && Math.max(ALIGNMENT_KEY.length,
    ...Object.keys(metadataSpec).map((key) => encoder.encode(key).length));
  for (let remaining = metadataCount; remaining > 0n; remaining--) {
    reader.reserve(remaining * 13n + tensorCount * minTensorBytes, "metadata and tensor directory");
    const key = metadataSpec ? await reader.text(keyLimit, "metadata key", true) :
      await reader.stringMatches(ALIGNMENT_KEY, "metadata key") ? "general.alignment" : null;
    const type = await reader.u32("metadata type");
    if (key === "general.alignment") {
      if (hasAlignment) throw new Error("Duplicate GGUF general.alignment metadata");
      if (type !== UINT32) throw new Error("GGUF general.alignment must be a UINT32");
      alignment = BigInt(await reader.u32("general.alignment"));
      if (alignment === 0n) throw new Error("GGUF general.alignment must be positive");
      hasAlignment = true;
    } else if (metadataSpec && Object.hasOwn(metadataSpec, key)) {
      if (metadata.has(key)) throw new Error(`Duplicate GGUF metadata ${key}`);
      metadata.set(key, await readMetadata(reader, type, metadataSpec[key], key));
    } else {
      await skipMetadataValue(reader, type);
    }
  }

  return { reader, tensorCount, minTensorBytes, metadata, alignment, size };
}

async function readDirectory(header, select) {
  const { reader, tensorCount, minTensorBytes, alignment, size } = header;
  const matches = new Map();
  for (let remaining = tensorCount; remaining > 0n; remaining--) {
    reader.reserve(remaining * minTensorBytes, "tensor directory");
    const name = await select(reader);
    const rank = await reader.u32("tensor rank");
    if (rank < 1 || rank > 8) {
      throw new Error(`Invalid GGUF tensor rank ${rank} at byte ${reader.pos - 4}`);
    }
    if (name !== null) {
      if (matches.has(name)) throw new Error(`GGUF tensor ${JSON.stringify(name)} has duplicate descriptors`);
      const dims = [];
      for (let i = 0; i < rank; i++) dims.push(await reader.u64("tensor dimension"));
      matches.set(name, {
        dims,
        type: await reader.u32("tensor type"),
        relativeOffset: await reader.u64("tensor offset"),
      });
    } else {
      reader.skip(rank * 8 + 12, "tensor descriptor");
    }
  }
  const directoryEnd = BigInt(reader.pos);
  const dataStart = directoryEnd + (alignment - directoryEnd % alignment) % alignment;
  return { dataStart, alignment, size, matches };
}

function tensorRange({ dataStart, alignment, size }, label, relativeOffset, byteLength) {
  const offset = dataStart + relativeOffset;
  const end = offset + byteLength;
  if (end > MAX_SAFE) throw new RangeError(`${label} byte range exceeds the safe integer range`);
  if (relativeOffset % alignment !== 0n) {
    throw new Error(`${label} offset ${relativeOffset} is not aligned to ${alignment} bytes`);
  }
  if (dataStart > size) throw new Error("Truncated GGUF padding before tensor data");
  if (end > size) throw new Error(`${label} points outside the GGUF file (truncated tensor data)`);
  return { offset: Number(offset), byteLength: Number(byteLength) };
}

/**
 * Find one rank-2 Q8_0 tensor in a little-endian GGUF v3 Blob. The returned
 * offset is absolute in the original Blob; no tensor data is read here.
 */
export async function findQ8Tensor(file, name) {
  if (typeof name !== "string" || name.length === 0 || /[\uD800-\uDFFF]/u.test(name)) {
    throw new TypeError("Tensor name must be a nonempty, well-formed string");
  }
  const encoded = encoder.encode(name);
  const directory = await readDirectory(await readHeader(file), async (reader) =>
    await reader.stringMatches(encoded, "tensor name") ? name : null);
  const label = `GGUF tensor ${JSON.stringify(name)}`;
  const match = directory.matches.get(name);
  if (!match) throw new Error(`${label} not found; check the exact tensor name`);
  if (match.dims.length !== 2) throw new Error(`${label} must have rank 2 (found ${match.dims.length})`);
  if (match.type !== Q8_0) throw new Error(`${label} must be Q8_0 (GGML type 8); found type ${match.type}`);
  const [columns, rows] = match.dims;
  if (columns === 0n || rows === 0n || columns % Q8_BLOCK_VALUES !== 0n) {
    throw new Error(`${label} needs positive rows and columns, with columns a multiple of 32`);
  }

  return {
    name,
    columns: Number(columns),
    rows: Number(rows),
    ...tensorRange(directory, label, match.relativeOffset, (columns / Q8_BLOCK_VALUES) * Q8_BLOCK_BYTES * rows),
  };
}

// Read the directory once and validate only the requested, checkpoint-specific tensor layouts.
export async function findGgufTensors(file, layouts) {
  return (await readGguf(file, layouts)).tensors;
}

// Mistral follows the last tensor; Qwen follows its disk-backed n-gram table.
export async function appendedGguf(file, alignment, rowBytes, lastTensor) {
  const encoded = lastTensor && encoder.encode(lastTensor);
  const directory = await readDirectory(await readHeader(file), async (reader) => {
    if (!encoded) return reader.text(1024, "tensor name");
    return await reader.stringMatches(encoded, "tensor name") ? lastTensor : null;
  });
  if (lastTensor && !directory.matches.has(lastTensor)) throw new Error(`GGUF tensor ${JSON.stringify(lastTensor)} not found`);
  let last = directory.dataStart;
  for (const [name, { dims, type, relativeOffset }] of directory.matches) {
    if (!name || dims.some((dim) => dim < 1n || dim > MAX_SAFE)) throw new Error("Invalid GGUF tensor dimensions");
    const label = `GGUF tensor ${JSON.stringify(name)}`;
    const bytes = BigInt(rowBytes(type, Number(dims[0]))) * dims.slice(1).reduce((product, n) => product * n, 1n);
    const { offset, byteLength } = tensorRange(directory, label, relativeOffset, bytes);
    const end = BigInt(offset + byteLength);
    if (end > last) last = end;
  }
  const step = alignment === undefined ? directory.alignment : BigInt(alignment);
  const offset = last + (step - last % step) % step;
  if (offset >= file.size) return null;
  const base = Number(offset);
  return { size: file.size - base, slice: (start, end) => file.slice(base + start, base + end) };
}

function sameMetadata(a, b) {
  if (!Array.isArray(a) || !Array.isArray(b)) return a === b;
  return a.length === b.length && a.every((value, index) => value === b[index]);
}

export async function readGguf(file, layouts, metadataSpec) {
  const files = Array.isArray(file) ? file : [file];
  if (files.length === 0) throw new Error("Select at least one GGUF file.");
  const headers = [];
  const metadata = new Map();
  for (const part of files) {
    const header = await readHeader(part, metadataSpec);
    headers.push(header);
    for (const [name, value] of header.metadata) {
      if (metadata.has(name) && !sameMetadata(metadata.get(name), value)) {
        throw new Error(`GGUF files disagree on ${name}. Select parts from the same model.`);
      }
      metadata.set(name, value);
    }
  }
  const defs = typeof layouts === "function" ? layouts(metadata) : layouts;
  const layoutsByName = new Map(defs.map((def) => [def.name, def]));
  const limit = Math.max(...defs.map(({ name }) => encoder.encode(name).byteLength));
  const select = async (reader) => {
    const name = await reader.shortName(limit);
    return layoutsByName.has(name) ? name : null;
  };
  const sources = new Map();
  for (const header of headers) {
    const directory = await readDirectory(header, select);
    for (const [name, found] of directory.matches) {
      if (sources.has(name)) throw new Error(`GGUF tensor ${JSON.stringify(name)} appears in multiple selected files.`);
      sources.set(name, { found, directory, file: header.reader.file });
    }
  }
  const ranges = new Map();
  for (const def of layoutsByName.values()) {
    const { name, type, otherStrides, optional } = def;
    const label = `GGUF tensor ${JSON.stringify(name)}`;
    const source = sources.get(name);
    if (!source) {
      if (optional) continue;
      throw new Error(`${label} not found`);
    }
    const { found, directory } = source;
    const dims = def.dimensionsByType?.get(found.type) ?? def.dims;
    const stride = found.type === type ? def.stride : otherStrides?.get(found.type);
    const actual = def.flattenInput && found.dims.length > 2
      ? [found.dims.slice(0, -1).reduce((product, n) => product * n, 1n), found.dims.at(-1)] : found.dims;
    const matchesShape = (shape) => shape.length === actual.length &&
      shape.every((dimension, i) => def.minimumLastDim && i === shape.length - 1
        ? BigInt(dimension) <= actual[i] : BigInt(dimension) === actual[i]);
    const physical = def.physicalShape;
    if (!stride || ![dims, ...(def.shapeAlternatives ?? [])].some(matchesShape) ||
      (physical && (physical.length !== found.dims.length || physical.some((d, i) => BigInt(d) !== found.dims[i])))) {
      const types = [type, ...(otherStrides?.keys() ?? [])].join(" or ");
      throw new Error(`${label} must have GGML type ${types} and shape ${(physical ?? dims).join(" x ")}; ` +
        `found type ${found.type} and shape ${found.dims.join(" x ")}`);
    }
    const numRows = actual.slice(1).reduce((product, n) => product * n, 1n);
    const { offset } = tensorRange(directory, label, found.relativeOffset, BigInt(stride) * numRows);
    const rows = Number(numRows);
    ranges.set(name, {
      name, type: found.type, columns: dims[0], rows, async readRows(start, count) {
        if (!Number.isSafeInteger(start) || !Number.isSafeInteger(count) ||
            start < 0 || count <= 0 || count > rows - start) {
          throw new RangeError(`Invalid row range for ${label}`);
        }
        const bytes = new Uint8Array(await source.file.slice(offset + start * stride, offset + (start + count) * stride).arrayBuffer());
        if (bytes.byteLength !== count * stride) throw new Error(`Truncated row read for ${label}`);
        return bytes;
      },
    });
  }
  return { tensors: ranges, metadata };
}
