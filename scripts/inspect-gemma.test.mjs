import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

function inspect(...args) {
    return spawnSync(process.execPath, [fileURLToPath(new URL("./inspect-gemma.mjs", import.meta.url)), ...args],
        { encoding: "utf8" });
}

test("Gemma estimate counts the output head once and budgets paged host KV", () => {
    const { status, stdout, stderr } = inspect();
    assert.equal(status, 0, stderr);
    assert.match(stdout, /Q4_0 +6\.237 GiB \(6697451520 bytes\)/);
    assert.match(stdout, /Q8_0 +11\.782 GiB \(12650741760 bytes\)/);
    assert.match(stdout, /2\/48 at 256 MiB, 8\/48 at 1024 MiB, 16\/48 at 2048 MiB/);
    assert.match(stdout, /1\/48 at 256 MiB, 4\/48 at 1024 MiB, 8\/48 at 2048 MiB/);
    assert.match(stdout, /0\/48 at 256 MiB, 0\/48 at 1024 MiB, 0\/48 at 2048 MiB/);
    assert.match(stdout, /4096 tokens +928\.0 MiB FP32 +464\.0 MiB FP16/);
});

test("Gemma inspector returns a nonzero status for invalid input", () => {
    const { status, stderr } = inspect(fileURLToPath(import.meta.url));
    assert.equal(status, 1);
    assert.match(stderr, /Invalid GGUF magic/);
});
