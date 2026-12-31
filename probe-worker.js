import { findQ8Tensor } from "./gguf.js";
import { generateFlash } from "./flash-engine.js";
import { makeDeepSeekVisionFixture, makeGenerationFixture, makeGlmFixture, makeGlmVisionFixture, makeMistralFixture, makeMistralVisionFixture,
    makeQwenFixture, makeQwenVisionFixture } from "./flash-fixture.js";
import { encodeDeepSeekImage, loadDeepSeekVision, v41ImageMarker } from "./deepseek-vision.js";
import { engramColumns } from "./deepseek41-engram.js";
import { createFlashKernels, prepareGemmaHead } from "./flash-kernels.js";
import { runFlashProbe } from "./flash-probe.js";
import { loadModel } from "./flash-weights.js";
import { createGemmaAttention } from "./gemma4-attention.js";
import { generateGemma } from "./gemma4-engine.js";
import { gemmaFileKey, openGemmaCheckpoint } from "./gemma4-kv.js";
import { encodeGemmaAudio, encodeGemmaImage, loadGemmaMedia } from "./gemma4-media.js";
import { createGemmaTimings } from "./gemma4-timings.js";
import { loadGemmaAssistant } from "./gemma4-weights.js";
import { checkGlmKda, createGlmKda } from "./glm-kda.js";
import { glmSpecials } from "./glm-tokenizer.js";
import { encodeGlmImage, loadGlmVision } from "./glm-vision.js";
import { checkMistralGdp, createMistralGdp } from "./mistral-gdp.js";
import { createMistralDecoder, mistralSquaredRelu } from "./mistral-layer.js";
import { encodeMistralImage, loadMistralVision } from "./mistral-vision.js";
import { createQ8Matvec, q8Reference, q8RowBytes, q8TileRows } from "./q8-matvec.js";
import { encodeQwenImage, loadQwenVision } from "./qwen-vision.js";
import { readLocalImage } from "./vision-image.js";
import { createVisionKernels } from "./vision-kernels.js";
import { availableLocalRam, createWeightCache, planWeightCache, weightSize } from "./weight-cache.js";

const rowLimit = 128;

function makeInput(columns) {
    return Float32Array.from({ length: columns }, (_, i) => ((i * 53 % 251) - 125) / 251);
}

function fixture(columns, rows) {
    const rowBytes = q8RowBytes(columns);
    const data = new Uint8Array(rowBytes * rows);
    const view = new DataView(data.buffer);
    const scales = [0x3c00, 0x3800, 0x0000, 0xbc00, 0x0401, 0x0001, 0x2e66];
    for (let row = 0; row < rows; row++) {
        for (let b = 0; b < columns / 32; b++) {
            const offset = row * rowBytes + b * 34;
            view.setUint16(offset, scales[(row + b) % scales.length], true);
            for (let lane = 0; lane < 32; lane++) {
                data[offset + 2 + lane] = (128 + row * 37 + b * 13 + lane * 53) & 255;
            }
        }
    }
    return { source: new Blob([data]), name: "Synthetic Q8_0", columns, rows, offset: 0 };
}

async function checkQwenKernels(kernels) {
    const arr = (...xs) => Float32Array.of(...xs);
    const attended = await kernels.attention(new Float32Array(8), arr(1, 1, 3, 3, -1, -1, 3, 2), null, 2, 2,
        arr(2, 4, 10, 20, 6, 8, 14, 28), 2);
    if (attended.join(",") !== "4,6,4,6,12,24,12,24") throw new Error("Qwen grouped attention selected the wrong value heads.");
    const step = kernels.createGdpState({ qkHeads: 2, qkWidth: 1, valueHeads: 4, valueHeadWidth: 1, householder: 1,
        cyclicHeads: true });
    const args = [arr(2, 3), arr(1, 1), arr(1, 2, 3, 4), arr(0.5, 0.5, 0.5, 0.5), arr(0.5, 0.5, 0.5, 0.5)];
    if ((await step(...args)).join(",") !== "1,3,3,6" || (await step(...args)).join(",") !== "1.25,3.75,3.75,7.5") {
        throw new Error("Qwen GDN recurrence differs from the two-step scalar reference.");
    }
    return "Qwen GDN recurrence and grouped attention matched scalar results.";
}

async function prepareImages(device, model, source, files, encoderFile, signal, fixture, weightCache) {
    const qwen = model.shape.family === "qwen";
    const glm = model.shape.family === "glm";
    const mistral = model.shape.family === "mistral5";
    self.postMessage({ progress: `Reading the ${model.name} vision encoder directory...` });
    const encoder = qwen ? await loadQwenVision(source, model.shape, encoderFile, fixture?.visionShape) :
        glm ? await loadGlmVision(encoderFile, model, fixture?.visionShape) :
        mistral ? await loadMistralVision(source, model.shape.embedding, encoderFile) :
        await loadDeepSeekVision(encoderFile, model, fixture?.visionShape);
    const encode = qwen ? encodeQwenImage : glm ? encodeGlmImage : mistral ? encodeMistralImage : encodeDeepSeekImage;
    signal.throwIfAborted();
    const kernels = await createVisionKernels(device, signal, weightCache);
    const images = [];
    for (const [i, file] of files.entries()) {
        signal.throwIfAborted();
        self.postMessage({ progress: `Reading local image ${i + 1}/${files.length}...` });
        const image = await readLocalImage(file);
        images.push(await encode(kernels, encoder, image, {
            ...fixture?.budget, signal,
            onProgress: (layer, layers) => self.postMessage({
                progress: `Encoding image ${i + 1}/${files.length}, vision block ${layer}/${layers}...`,
            }),
        }));
    }
    return images;
}

async function prepareGemmaMedia(kernels, options, signal) {
    const images = options.imageFiles ?? [], frames = options.videoFrames ?? [], samples = options.audioSamples;
    if (!images.length && !frames.length && !samples) return [];
    self.postMessage({ progress: "Reading the Gemma 4 Unified media projector..." });
    const projector = await loadGemmaMedia(options.visionFile, Boolean(images.length || frames.length), Boolean(samples));
    const media = [];
    for (const [i, file] of images.entries()) {
        signal.throwIfAborted();
        self.postMessage({ progress: `Projecting local Gemma image ${i + 1}/${images.length}...` });
        const rows = await encodeGemmaImage(kernels, projector, await readLocalImage(file), { signal });
        media.push({ kind: "image", rows });
    }
    for (const [i, { image, timestamp }] of frames.entries()) {
        signal.throwIfAborted();
        self.postMessage({ progress: `Projecting local Gemma video frame ${i + 1}/${frames.length}...` });
        const rows = await encodeGemmaImage(kernels, projector, image, { budget: 70, signal, fitted: true });
        media.push({ kind: "video", timestamp, rows });
    }
    if (samples) {
        self.postMessage({ progress: "Projecting local Gemma audio..." });
        media.push({ kind: "audio", rows: await encodeGemmaAudio(kernels, projector, samples, signal) });
    }
    return media;
}

async function checkMistralRollback(kernels, model, signal) {
    const plain = createMistralDecoder(kernels, model), batched = createMistralDecoder(kernels, model);
    const id = (piece) => model.tokens.indexOf(piece);
    const equal = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
    async function step(decoder, piece, position) {
        const token = await decoder.begin(id(piece));
        for (const [layer, weights] of model.layers.entries()) {
            signal.throwIfAborted();
            await decoder.block(weights, token, layer, position);
        }
        return (await decoder.features([token]))[0];
    }
    for (const [position, piece] of [..."abcde"].entries()) {
        await step(plain, piece, position);
        await step(batched, piece, position);
    }
    const first = await step(plain, "y", 5);
    const pair = [await batched.begin(id("y")), await batched.begin(id("x"))];
    for (const [layer, weights] of model.layers.entries()) {
        signal.throwIfAborted();
        await batched.blockRows(weights, pair, layer, 5, true);
    }
    const [checked] = await batched.features(pair);
    if (!equal(checked, first)) throw new Error("MTP verifier let a future draft change the preceding target row.");
    await batched.settlePair(5, false);
    if (!equal(await step(plain, "z", 6), await step(batched, "z", 6))) {
        throw new Error("MTP rollback did not restore the target recurrent and attention histories.");
    }
}

async function checkMistralGpuFfn(kernels, model) {
    const { blocks, latent, hidden, clamp } = model.shape;
    const weights = model.layers[blocks.findIndex((block) => block.endsWith("E"))];
    const up = weights.tensor("ffn_up_exps"), down = weights.tensor("ffn_down_exps");
    const inputs = Array.from({ length: 3 }, (_, row) =>
        Float32Array.from({ length: latent }, (_, col) => Math.sin(row * 7 + col) / (1 + col % 29)));
    const routes = [[0, 2], [1, 0], [2, 0]].map((ids) => [
        { id: ids[0], weight: 0.25 }, { id: ids[1], weight: 1.25 },
    ]);
    const actual = await kernels.mistralFfn(up, down, inputs, clamp, routes);
    const options = { floatQ8: true, floatK: true };
    let error = 0;
    for (const [row, input] of inputs.entries()) {
        const expected = new Float32Array(latent);
        for (const { id, weight } of routes[row]) {
            const expanded = await kernels.matvec(up, input, id * hidden, hidden, options);
            const result = await kernels.matvec(down, mistralSquaredRelu(expanded, clamp), id * latent, latent, options);
            for (let col = 0; col < latent; col++) expected[col] += Math.fround(result[col] * weight);
        }
        for (let col = 0; col < latent; col++) error = Math.max(error, Math.abs(actual[row][col] - expected[col]));
    }
    if (!(error < 1e-5)) throw new Error(`Grouped Mistral expert output disagrees with independent projections: ${error}.`);
    return `${model.name} grouped GPU experts matched independent projections (max error ${error.toExponential(2)}).`;
}

async function runMistralMtpTest(device, signal) {
    const kernels = await createFlashKernels(device, signal);
    kernels.createGdpState = await createMistralGdp(device, signal);
    const reports = [];
    for (const flash of [false, true]) {
        const { file, shape } = makeMistralFixture(flash, "M-*E", { mtp: "moe" });
        const model = await loadModel(file, shape, { mistralMtp: true });
        self.postMessage({ progress: `Checking ${model.name} target verification and rollback...` });
        await checkMistralRollback(kernels, model, signal);
        async function run(mistralMtp, temperature = 0, maxTokens = 8) {
            const ids = [];
            let text = "", draws = 0;
            const result = await generateFlash(kernels, model, {
                messages: [{ role: "user", content: "aaa" }], maxTokens, temperature, mistralMtp, signal,
                minP: temperature ? 0 : 0.05,
                random: () => ((++draws * 7919) % 1000) / 1000,
                onToken(token) {
                    if (token.id !== undefined) ids.push(token.id);
                    text += token.text;
                },
            });
            return { ...result, ids, text, draws };
        }
        const plain = await run(false), spec = await run(true);
        if (plain.ids.join() !== spec.ids.join() || plain.reason !== "eos" || spec.reason !== "eos" ||
            spec.text !== "!xyzrs" || spec.mtp.proposed !== 4 || spec.mtp.accepted !== 3 || spec.mtp.rollbacks !== 1) {
            throw new Error(`${model.name} MTP did not match greedy generation and exercise a rejected draft.`);
        }
        if (flash) {
            const a = await run(false, 2, 5), b = await run(true, 2, 5);
            if (a.ids.join() !== b.ids.join() || a.reason !== b.reason || a.draws !== b.draws) {
                throw new Error("Mistral MTP consumed different target samples with the same random sequence.");
            }
            const tail = await run(true, 0, 1);
            if (tail.text !== "!" || tail.reason !== "length" || tail.mtp.proposed !== 0) {
                throw new Error("Mistral MTP did not respect the remaining token budget.");
            }
            reports.push("Sampled output and random draw count matched ordinary decoding.");
        }
        self.postMessage({ text: spec.text });
        reports.push(`${model.name}: 3 of 4 proposals accepted (including EOS); rejected draft rolled back without changing target output.`);
    }
    return reports;
}

async function runGeneration(device, files, options, selfTest, signal, session) {
    const started = performance.now();
    const cached = session?.runtime;
    if (!cached) self.postMessage({ progress: "Reading the GGUF directory and tokenizer..." });
    const v41VisionTest = selfTest === "v41-vision";
    const deepSeekVisionTest = v41VisionTest || selfTest === "v4-vision";
    const v41Test = selfTest === "v41" || v41VisionTest;
    const glmVisionTest = selfTest === "glm-vision";
    const glmFlashTest = selfTest === "glm-flash" || glmVisionTest;
    const glmTest = selfTest === "glm-full" || glmFlashTest;
    const mistralVisionTest = selfTest === "mistral-vision";
    const mistralTest = mistralVisionTest || selfTest === "mistral-nano" || selfTest === "mistral-flash";
    const qwenVisionTest = selfTest === "qwen38-vision" || selfTest === "qwen35-vision";
    const qwenTest = qwenVisionTest || selfTest === "qwen38" || selfTest === "qwen35";
    const visionTest = deepSeekVisionTest || glmVisionTest || mistralVisionTest || qwenVisionTest;
    let fixture = null;
    if (deepSeekVisionTest) fixture = makeDeepSeekVisionFixture(v41VisionTest);
    else if (qwenVisionTest) fixture = makeQwenVisionFixture(selfTest === "qwen38-vision");
    else if (qwenTest) fixture = makeQwenFixture(selfTest === "qwen38");
    else if (mistralVisionTest) fixture = makeMistralVisionFixture();
    else if (mistralTest) fixture = makeMistralFixture(selfTest === "mistral-flash");
    else if (glmVisionTest) fixture = makeGlmVisionFixture();
    else if (glmTest) fixture = makeGlmFixture(glmFlashTest);
    else if (v41Test) fixture = makeGenerationFixture(6, { variant: "v41" });
    else if (selfTest) fixture = makeGenerationFixture();
    const source = fixture?.files ?? fixture?.file ?? files;
    const model = cached?.model ?? await loadModel(source, fixture?.shape, { mistralMtp: options?.mistralMtp });
    const gemma = model.shape.family === "gemma4";
    if (!gemma && (options?.gemmaOnly || options?.gemmaAssistantFile || options?.audioSamples || options?.videoFrames?.length)) {
        throw new Error("The Gemma API, Gemma assistant, local audio and video require Gemma 4 12B Unified.");
    }
    if (options?.mistralMtp && !model.mtp) throw new Error("MTP requires Mistral 5 weights with a built-in draft block.");
    signal.throwIfAborted();
    // Only the early start is optional. A failed build is evicted and the
    // normal projection will retry it and report any persistent error.
    if (gemma && !cached) void prepareGemmaHead(device, model).catch(() => {});
    const reports = [];
    if (session?.deviceLost) {
        reports.push("The previous WebGPU device was lost; the model was reloaded.");
        session.deviceLost = false;
    }
    let { weightCache, kvLimit, kernels, ramNote } = cached ?? {};
    // Cached kernels and weight tiles use the active turn's abort signal, not the first turn's.
    const reusable = gemma && session;
    const kernelSignal = reusable ? { throwIfAborted: () => active?.signal.throwIfAborted() } : signal;
    function cacheStatus() {
        if (!weightCache) return "";
        const { gpuBytes, gpuLimit, ramBytes, ramLimit } = weightCache.stats();
        return `\nWeights in GPU memory: ${weightSize(gpuBytes)} / ${weightSize(gpuLimit)}; ` +
            `RAM: ${weightSize(ramBytes)} / ${weightSize(ramLimit)}.`;
    }
    if (cached) {
        reports.push("Reused the loaded Gemma model and weight caches.");
        self.postMessage({ progress: "Using cached model weights..." + cacheStatus() });
    } else if (!selfTest || options?.weightCache) {
        const settings = options.weightCache ?? {};
        const available = !gemma && settings.gpuGiB === 0 && settings.ramGiB === 0 ? null : await availableLocalRam(signal);
        const mediaWeights = options.imageFiles?.length || options.audioSamples || options.videoFrames?.length
            ? options.visionFile?.size ?? 0 : 0;
        const bytes = (Array.isArray(source) ? source : [source]).reduce((sum, file) => sum + file.size,
            mediaWeights + (options.gemmaAssistantFile?.size ?? 0));
        if (gemma && available !== null) kvLimit = Math.min(4 * 1024 ** 3, Math.floor(available / 4));
        const budget = planWeightCache(bytes, available === null ? null : available - (kvLimit ?? 0), settings);
        weightCache = createWeightCache(device, budget, {
            signal: kernelSignal, measureRam: available === null ? undefined : () => availableLocalRam(reusable ? active?.signal : signal),
        });
        self.postMessage({ progress: "Preparing GPU pipelines..." + cacheStatus() });
        if (available === null && settings.ramGiB == null) {
            ramNote = "Automatic RAM budgeting is unavailable. Use the local RAM-aware server or set a manual RAM cache limit.";
        }
    }
    if (ramNote) reports.push(ramNote);
    const before = weightCache?.stats();
    kernels ??= await createFlashKernels(device, kernelSignal, weightCache);
    const setupBefore = gemma ? kernels.gemmaSetupStats() : null;
    if (model.shape.arch === "glm5-next") {
        kernels.createKdaState = await createGlmKda(device, signal);
        if (selfTest === "glm-flash") reports.push(await checkGlmKda(kernels.createKdaState));
    }
    if (model.shape.family === "mistral5" || model.shape.family === "qwen") {
        kernels.createGdpState = await createMistralGdp(device, signal);
        if (selfTest === "mistral-nano") reports.push(await checkMistralGdp(kernels.createGdpState));
        if (selfTest === "mistral-nano" || selfTest === "mistral-flash") reports.push(await checkMistralGpuFfn(kernels, model));
        if (selfTest === "qwen38") reports.push(await checkQwenKernels(kernels));
    }
    const selectedOptions = selfTest ? {
        messages: [{ role: "user", content: v41Test ? "aaaaa" : "aaa" }], maxTokens: 3,
    } : options;
    let imageFiles = selectedOptions.imageFiles ?? [];
    if (visionTest) {
        const { width, height, rgba } = fixture.image;
        const canvas = new OffscreenCanvas(width, height);
        canvas.getContext("2d").putImageData(new ImageData(rgba, width, height), 0, 0);
        imageFiles = [await canvas.convertToBlob({ type: "image/png" })];
    }
    const images = !gemma && imageFiles.length ? await prepareImages(device, model, Array.isArray(source) ? source[0] : source,
        imageFiles, fixture?.visionFile ?? selectedOptions.visionFile, signal, fixture, weightCache) : [];
    const timings = gemma ? createGemmaTimings(started) : null;
    let gemmaOptions;
    if (gemma) {
        kernels.gemmaAttention ??= await createGemmaAttention(device, kernelSignal);
        const gemmaMedia = await prepareGemmaMedia(kernels, selectedOptions, signal);
        const assistant = cached ? cached.assistant : options.gemmaAssistantFile
            ? await loadGemmaAssistant(options.gemmaAssistantFile, model) : undefined;
        if (reusable && !cached && session.gpu?.device === device) {
            session.runtime = { model, kernels, weightCache, kvLimit, ramNote, assistant, promptCache: {} };
        }
        if (options.gemmaHalfKv) reports.push("Gemma FP16 KV enabled for host and GPU pages and any disk checkpoint.");
        let checkpoint;
        if (options.gemmaDiskKv) {
            if (gemmaMedia.length) reports.push("Disk KV checkpoints are text-only; no media prompt was saved.");
            else {
                try {
                    const verify = async () => {
                        const key = await gemmaFileKey(Array.isArray(source) ? source : [source], signal,
                            (done, total) => self.postMessage({ progress: `Verifying disk KV checkpoint identity: ${weightSize(done)} / ${weightSize(total)}...` }));
                        self.postMessage({ gemmaKvKey: key });
                        return key;
                    };
                    checkpoint = await openGemmaCheckpoint(options.gemmaKvKey ?? verify, signal, { prefix: options.gemmaPrefixKv });
                }
                catch (error) {
                    signal.throwIfAborted();
                    reports.push(`Disk KV checkpoint unavailable: ${error.message}`);
                }
            }
        }
        if (gemmaMedia.length) reports.push(`${gemmaMedia.length} local media segment(s), ` +
            `${gemmaMedia.reduce((sum, segment) => sum + segment.rows.length, 0)} media tokens.`);
        gemmaOptions = { gemmaMedia, assistant, checkpoint, promptCache: session?.runtime?.promptCache, kvLimit,
            onPrefillStart: timings.onPrefillStart, onPrefillEnd: timings.onPrefillEnd,
            onCheckpoint: (message) => reports.push(message),
            onOptimization: (message) => reports.push(message) };
    }
    if (visionTest) {
        const image = images[0];
        const cols = deepSeekVisionTest ? 2 : glmVisionTest ? 3 : 4, rows = deepSeekVisionTest || mistralVisionTest ? 3 : 2;
        const name = mistralVisionTest ? "Mistral" : model.name;
        if (image.cols !== cols || image.rows !== rows || (mistralVisionTest && !image.breaks) ||
            image.data.length !== cols * rows * model.shape.embedding) {
            throw new Error(`${name} vision projected the wrong patch grid.`);
        }
        const maxError = Math.max(...fixture.reference.map(([i, v]) => Math.abs(image.data[i] - v)));
        if (!(maxError <= (deepSeekVisionTest ? 2e-3 : 2e-5))) {
            throw new Error(`${name} image embeddings differ from the scalar reference (${maxError}).`);
        }
        reports.push(`${name} vision matched ${mistralVisionTest ? "DS4 " : ""}scalar embedding samples (max error ${maxError.toExponential(2)}).`);
        const vector = model.head.vector;
        const marker = deepSeekVisionTest && !v41VisionTest ? model.shape.vocab : model.tokens.indexOf(v41VisionTest ? v41ImageMarker :
            qwenVisionTest ? "<|image_pad|>" : glmVisionTest ? glmSpecials.image : "[IMG]");
        model.head.vector = (name, row) => {
            if (name === "token_embd" && row === marker) throw new Error(`${model.name} used a placeholder instead of an image row.`);
            return vector(name, row);
        };
        reports.push(`${name} vision passed: decoded a local PNG, projected a ${cols} x ${rows} grid, and used its embeddings in generation.`);
    }
    const indexKeyCounts = [];
    let ngramReads = 0;
    let engramReads = 0, visualRoutes = 0;
    if (v41VisionTest) {
        for (const layer of model.layers) {
            const vector = layer.vector;
            layer.vector = (name, row) => {
                if (name === "exp_probs_b_vl") visualRoutes++;
                return vector(name, row);
            };
        }
        for (const i of model.shape.engramLayers) {
            const tensor = model.layers[i].tensor("engram_embd"), readRows = tensor.readRows;
            tensor.readRows = (row, count) => {
                engramReads += count;
                return readRows(row, count);
            };
        }
    }
    if (qwenTest) {
        const vector = model.head.vector;
        model.head.vector = (name, row) => {
            if (name === "ngrams") ngramReads++;
            return vector(name, row);
        };
    }
    if (fixture) {
        const indexScores = kernels.indexScores;
        kernels.indexScores = (query, keys, ...args) => {
            indexKeyCounts.push(keys.length);
            return indexScores(query, keys, ...args);
        };
    }
    let lastProgress = -Infinity;
    let fixtureOutput = "";
    const result = await (gemma ? generateGemma : generateFlash)(kernels, model, {
        ...selectedOptions, ...gemmaOptions, images, signal,
        onProgress({ stage, first, current, total, layer, layers, prefixLayers }) {
            const time = performance.now();
            if (time - lastProgress < 150) return;
            lastProgress = time;
            if (stage === "draft") {
                self.postMessage({ progress: `MTP drafting token ${current}/${total}...` + cacheStatus() });
                return;
            }
            if (stage === "resident") {
                const mode = prefixLayers ? `GPU prefix (${prefixLayers}/${model.layers.length} layers)` : "GPU-resident";
                self.postMessage({ progress: `${mode} decode token ${current}/${total}...` + cacheStatus() });
                return;
            }
            const phase = stage === "prefill" ? "Prompt" : stage === "verify" ? "MTP verifying" : "Generation";
            const step = layer === layers ? "output head" : `layer ${layer + 1}/${layers}`;
            const range = first && first !== current ? `tokens ${first}-${current}` : `token ${current}`;
            self.postMessage({ progress: `${phase} ${range}/${total}, ${step}...` + cacheStatus() });
        },
        onToken({ text, id }) {
            timings?.onToken(id);
            if (fixture) fixtureOutput += text;
            if (gemma && options.perfProbe && id !== undefined) self.postMessage({ text, tokenId: id });
            else if (text) self.postMessage({ text });
        },
    });
    const indexed = qwenTest || (deepSeekVisionTest && !v41VisionTest) ? (indexKeyCounts.length === result.promptTokens - 6 &&
        indexKeyCounts.every((width, i) => width === Math.floor((i + 8) / 4))) :
        mistralTest ? (indexKeyCounts.length === result.promptTokens - 3 && indexKeyCounts.every((width, i) => width === i + 5)) :
        glmTest ? (glmFlashTest ? (indexKeyCounts.length === result.promptTokens - 3 &&
        indexKeyCounts.every((width, i) => width === Math.floor((i + 5) / 4))) :
        indexKeyCounts.length === 28 && indexKeyCounts.at(-1) === 10) : v41VisionTest
        ? indexKeyCounts.includes(result.promptTokens + 1) : v41Test
        ? indexKeyCounts.slice(-6).join(",") === "4,9,1,5,10,2" : indexKeyCounts.length === 1;
    const baseTokens = qwenTest ? model.shape.variant === "qwen38" ? 17 : 25 : mistralTest ? 6 : v41Test || glmTest ? 9 : 7;
    const imageTokens = qwenVisionTest ? 10 : mistralVisionTest || (deepSeekVisionTest && !v41VisionTest) ? 15 :
        glmVisionTest ? 8 : v41VisionTest ? 11 : 0;
    const promptTokens = baseTokens + imageTokens;
    const lookup = !qwenTest || ngramReads === (result.promptTokens + 1) * (model.shape.ngram - 1) * model.shape.ngramHeads;
    const v41VisionRouting = !v41VisionTest || (visualRoutes === imageTokens * model.layers.length &&
        engramReads === (baseTokens + 1) * model.shape.engramLayers.length * engramColumns);
    if (fixture && (fixtureOutput !== "!" || result.generated !== 1 || result.reason !== "eos" ||
        result.promptTokens !== promptTokens || !indexed || !lookup || !v41VisionRouting)) {
        throw new Error(`Unexpected ${model.name} self-test result: ${result.generated} generated, ` +
            `stop ${result.reason}, index widths [${indexKeyCounts.join(", ")}].`);
    }
    if (weightCache) {
        const { gpuHits, ramHits, fileBytes, gpuReduced, ramReduced, monitorUnavailable,
            streamBytes, streamWindows, streamWaits, streamWaitMs, streamReduced } = weightCache.stats();
        reports.push(cacheStatus().trim(), `Projection weights supplied by GPU: ${weightSize(gpuHits - before.gpuHits)}; ` +
            `RAM: ${weightSize(ramHits - before.ramHits)}; local file: ${weightSize(fileBytes - before.fileBytes)}.`);
        if (streamWindows > before.streamWindows) {
            reports.push(`Streamed ${weightSize(streamBytes - before.streamBytes)} of weights in ${streamWindows - before.streamWindows} windows. ` +
                `Waited ${(streamWaitMs - before.streamWaitMs).toFixed(1)} ms for a free staging buffer (${streamWaits - before.streamWaits} waits).`);
        }
        if (streamReduced) reports.push("Weight streaming switched to individual tiles after a GPU allocation failure.");
        if (gpuReduced) reports.push("GPU weight cache was released after a WebGPU out-of-memory error; streaming continued.");
        if (ramReduced) reports.push("Weight cache budgets were reduced to preserve available system memory.");
        if (monitorUnavailable) reports.push("The local memory probe stopped responding; weight caches stopped growing.");
    }
    const size = (n) => n < 1024 ** 2 ? `${(n / 1024).toFixed(1)} KiB` : weightSize(n);
    if (setupBefore) {
        const { bytes, hits, reusedBytes, disabled } = kernels.gemmaSetupStats();
        if (hits > setupBefore.hits) {
            reports.push(`GPU parameter cache recorded ${hits - setupBefore.hits} hits and avoided ${size(reusedBytes - setupBefore.reusedBytes)} ` +
                `of uploads. Retained ${size(bytes)} of immutable parameters.`);
        }
        if (disabled) reports.push("GPU parameter caching was disabled after an allocation failure.");
    }
    if (result.reusedReplyTokens !== undefined) {
        const format = result.keepEmptyThought ? "Keeping empty thought markers can change answers." : "Standard chat template.";
        reports.push(`Experimental Gemma reply KV reused ${result.reusedReplyTokens} generated token(s). ${format}`);
    }
    if (result.prefillKv) {
        const { uploadedBytes, reusedBytes, peakBytes } = result.prefillKv;
        reports.push(`Fused prefill reused ${size(reusedBytes)} of KV on the GPU and uploaded ${size(uploadedBytes)} ` +
            `of prior KV. Peak retained KV was ${size(peakBytes)}.`);
    }
    if (result.decodeKv) {
        const { uploadedBytes, reusedBytes } = result.decodeKv;
        reports.push(`Decode startup reused ${size(reusedBytes)} of GPU KV from prefill and uploaded ${size(uploadedBytes)} from host memory.`);
    }
    const stop = result.reason === "eos" ? "EOS" : "token limit";
    const summary = [
        ...(timings?.reports(result) ?? []),
        ...(result.fourQueryBatches !== undefined ? [`Gemma four-query attention ran on ${result.fourQueryBatches} prefill batch(es).`] : []),
        ...(result.pagedFusions !== undefined ? [`Gemma paged fusion ran ${result.pagedFusions} times across prefill and decode.`] : []),
        ...reports,
        ...(visionTest ? [] : qwenTest ? [`${model.name} synthetic model passed (GDN, QSA, and ${ngramReads} sparse n-gram row reads).`]
            : mistralTest ? [`${model.name} synthetic model passed (GDP, sparse attention, and ${model.shape.biasSpace}-biased routing).`]
            : glmTest ? [`${model.name} synthetic model passed (${glmFlashTest ? "pooled DSA and KDA" : "DSA and reused index selections"}).`]
            : fixture ? [v41Test ? "V4.1 synthetic model passed: Engram, shared KV, and candidate filtering exercised."
            : "Synthetic model passed: raw, indexed, and heavily compressed attention exercised."] : []),
        ...(!fixture ? [`${model.name} (${model.quantization}), ${model.layers.length} layers.`] : []),
        ...(!fixture && images.length ? [`${images.length} local image(s), ${images.reduce((n, image) => n + image.cols * image.rows, 0)} image tokens.`] : []),
        ...(result.mtp ? [`MTP: ${result.mtp.accepted} of ${result.mtp.proposed} proposals accepted (including any EOS); ${result.mtp.rollbacks} rollbacks.`] : []),
        ...(result.partialSteps ? [`Partially resident Gemma decode used ${result.partialLayers}/${model.layers.length} layers, ` +
            `${result.partialSteps} token step(s) (${result.residentKernel}), paged output head.`] : []),
        ...(result.residentSteps ? [`GPU-resident Gemma decode: ${result.residentSteps} token step(s) (${result.residentKernel}).`] : []),
        ...(result.residentPairs ? [`GPU-chained greedy decode: ${result.residentPairs} pair readback(s).`] : []),
        `${result.promptTokens} prompt token(s); ${result.generated} generated. Stopped at ${stop}.`,
    ];
    return gemma ? { reports: summary, usage: result } : summary;
}

async function requestProbeDevice(generation, generationSelfTest, powerPreference = "high-performance", profile = false) {
    if (!navigator.gpu) {
        throw new Error("WebGPU is unavailable. Use a WebGPU-enabled browser over localhost or HTTPS.");
    }
    const adapter = await navigator.gpu.requestAdapter({ powerPreference });
    if (!adapter) throw new Error("The browser did not provide a WebGPU adapter.");

    const info = adapter.info;
    const hardware = info?.description || [info?.vendor, info?.architecture].filter(Boolean).join(" ");
    const label = (info?.isFallbackAdapter ? "Fallback WebGPU" : "WebGPU") + (hardware ? `: ${hardware}` : "");
    const useSubgroups = (generation || generationSelfTest === "gemma") &&
        info?.subgroupMinSize === 32 && info.subgroupMaxSize === 32 &&
        adapter.features.has("subgroups") && navigator.gpu.wgslLanguageFeatures?.has("subgroup_id");
    const requiredFeatures = useSubgroups ? ["subgroups"] : [];
    if (profile && adapter.features.has("timestamp-query")) {
        try {
            const device = await adapter.requestDevice({ requiredFeatures: [...requiredFeatures, "timestamp-query"] });
            return { device, label };
        } catch {
            // A request can consume its adapter even on failure. Retry once
            // with a fresh adapter and the ordinary inference features.
            return requestProbeDevice(generation, generationSelfTest, powerPreference);
        }
    }
    const device = await adapter.requestDevice({ requiredFeatures });
    return { device, label };
}

async function runProbe({ file, files, name, layer, generation, generationSelfTest, benchmark }, signal, session) {
    const gpu = session?.gpu ?? await requestProbeDevice(generation || benchmark, generationSelfTest, benchmark?.powerPreference, benchmark?.profile);
    const { device, label } = gpu;
    if (session && !session.gpu) {
        session.gpu = gpu;
        void device.lost.then(() => {
            if (session.gpu === gpu) {
                session.gpu = null;
                session.runtime = null;
                session.deviceLost = true;
            }
        });
    }
    try {
        if (benchmark) {
            const { runGemmaBenchmark } = await import("./gemma4-benchmark.js");
            await runGemmaBenchmark(device, files, benchmark, signal, (data) => self.postMessage(data));
            return { adapter: label, reports: ["Gemma benchmark complete. Review the comparisons before exporting."] };
        }
        if (generationSelfTest === "mistral-mtp") return { adapter: label, reports: await runMistralMtpTest(device, signal) };
        if (generationSelfTest === "gemma") {
            const { runGemmaProbe } = await import("./gemma4-probe.js");
            return { adapter: label, reports: await runGemmaProbe(device, signal) };
        }
        const paired = new Map([
            ["glm", ["glm-full", "glm-flash"]], ["mistral", ["mistral-nano", "mistral-flash"]],
            ["qwen", ["qwen38", "qwen35"]], ["qwen-vision", ["qwen38-vision", "qwen35-vision"]],
            ["deepseek-vision", ["v4-vision", "v41-vision"]],
        ]).get(generationSelfTest);
        if (paired) {
            const reports = [];
            for (const test of paired) {
                signal.throwIfAborted();
                reports.push(...await runGeneration(device, files, generation, test, signal));
            }
            return { adapter: label, reports };
        }
        if (generation || generationSelfTest) {
            const reports = await runGeneration(device, session?.files ?? files, generation, generationSelfTest, signal, session);
            return { adapter: label, ...(Array.isArray(reports) ? { reports } : reports) };
        }
        if (layer) return { adapter: label, reports: await runFlashProbe(device, file) };
        const cases = file
            ? [{ ...await findQ8Tensor(file, name), source: file }]
            : [fixture(32, 3), fixture(96, 5), fixture(4096, 9)];
        const matvec = await createQ8Matvec(device);
        const reports = [];
        for (const { source, name, columns, rows, offset } of cases) {
            const checked = Math.min(rows, rowLimit);
            const tileRows = Math.min(checked, q8TileRows(columns, device.limits));
            const rowBytes = q8RowBytes(columns);
            const input = makeInput(columns);
            let maxError = 0;
            for (let row = 0; row < checked; row += tileRows) {
                const count = Math.min(tileRows, checked - row);
                const start = offset + row * rowBytes;
                const packed = new Uint8Array(await source.slice(start, start + count * rowBytes).arrayBuffer());
                const result = await matvec(packed, input, count);
                const { reference, tolerance } = q8Reference(packed, input, count);
                for (let i = 0; i < count; i++) {
                    const error = Math.abs(result[i] - reference[i]);
                    if (!Number.isFinite(error) || error > tolerance[i]) {
                        throw new Error(`${name}, row ${row + i}: GPU ${result[i]}, CPU ${reference[i]} (tolerance ${tolerance[i]}).`);
                    }
                    maxError = Math.max(maxError, error);
                }
            }
            reports.push(`${name} (${rows} x ${columns}): checked ${checked} row(s), max absolute error ${maxError.toExponential(2)}.`);
        }
        return { adapter: label, reports };
    } finally {
        if (!session?.runtime) {
            if (session) session.gpu = null;
            device.destroy();
        }
    }
}

let active, warmSession;
self.addEventListener("message", async ({ data }) => {
    if (data.cancel) {
        if (warmSession?.runtime) warmSession.runtime.promptCache.prefix = null;
        active?.abort();
        return;
    }
    if (data.resetChat) {
        if (!active && warmSession?.runtime) warmSession.runtime.promptCache.prefix = null;
        return;
    }
    if (active) {
        self.postMessage({ ok: false, message: "A WebGPU operation is already running." });
        return;
    }
    const controller = new AbortController();
    active = controller;
    let session;
    try {
        if (data.keepWarm) {
            const g = data.generation;
            if (!g || data.benchmark || data.generationSelfTest || g.imageFiles?.length || g.audioSamples || g.videoFrames?.length) {
                throw new Error("Only text chat turns can reuse a loaded model session.");
            }
            if (Boolean(data.files) === Boolean(warmSession)) {
                throw new Error("Chat model selection changed; start a new model session.");
            }
            session = warmSession ?? { files: data.files };
        } else if (warmSession) {
            throw new Error("A loaded chat model must be released before starting diagnostics.");
        }
        const result = await runProbe(data, controller.signal, session);
        controller.signal.throwIfAborted();
        warmSession = session?.runtime ? session : undefined;
        self.postMessage({ ok: true, ...result, ...(warmSession ? { warm: true } : {}) });
    } catch (error) {
        if (controller.signal.aborted) {
            if (session?.runtime) session.runtime.promptCache.prefix = null;
            warmSession = error === controller.signal.reason && session?.runtime ? session : undefined;
            if (!warmSession) session?.gpu?.device.destroy();
            self.postMessage({ stopped: true, ...(warmSession ? { warm: true } : {}) });
        } else {
            (session ?? warmSession)?.gpu?.device.destroy();
            warmSession = undefined;
            self.postMessage({ ok: false, message: error.message });
        }
    } finally {
        active = null;
    }
});
