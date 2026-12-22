import { createFlashLayerState, decodeFlashBlock, decodeFlashImageBlock, embeddingStreams, flashLogits } from "./flash-layer.js";
import { createFlashTokenizer } from "./flash-tokenizer.js";
import { createDeepSeek41Decoder } from "./deepseek41-layer.js";
import { createGlmDecoder } from "./glm-layer.js";
import { createGlmTokenizer } from "./glm-tokenizer.js";
import { createMistralDecoder, createMistralDraft } from "./mistral-layer.js";
import { createMistralTokenizer } from "./mistral-tokenizer.js";
import { createQwenDecoder } from "./qwen-layer.js";
import { createQwenTokenizer } from "./qwen-tokenizer.js";

const mistralPrefillRows = 8;

export function sampleFlashToken(logits, temperature, { topP = 1, minP = 0.05, random = Math.random } = {}) {
    let best = -1;
    for (let i = 0; i < logits.length; i++) {
        if (Number.isFinite(logits[i]) && (best < 0 || logits[i] > logits[best])) best = i;
    }
    if (best < 0) throw new Error("No finite output logits.");
    if (temperature === 0) return best;
    let mass = 0;
    const candidates = [];
    for (let i = 0; i < logits.length; i++) {
        if (!Number.isFinite(logits[i])) continue;
        const p = Math.exp((logits[i] - logits[best]) / temperature);
        mass += p;
        if (p >= minP && p > 0) candidates.push({ id: i, p });
    }
    candidates.sort((a, b) => b.p - a.p || a.id - b.id);
    let kept = 0;
    let count = 0;
    do {
        kept += candidates[count++].p;
    } while (count < candidates.length && kept < topP * mass);
    let draw = random() * kept;
    for (let i = 0; i < count; i++) {
        draw -= candidates[i].p;
        if (draw < 0) return candidates[i].id;
    }
    return candidates[count - 1].id;
}

export async function generateFlash(kernels, model, {
    messages, thinking = false, thinkLevel = 75, mistralEffort = "high", maxTokens, temperature = 0, topP = 1, minP = 0.05,
    images = [], mistralMtp = false, random = Math.random, signal, onProgress, onToken,
}) {
    if (!Number.isSafeInteger(maxTokens) || maxTokens < 1) throw new Error("Set a positive generation length.");
    if (!(Number.isFinite(temperature) && temperature >= 0 && topP > 0 && topP <= 1 && minP >= 0 && minP <= 1)) {
        throw new Error("Invalid sampling settings.");
    }
    const { shape, layers, head, context } = model;
    const v41 = shape.variant === "v41";
    const visionExp = shape.variant === "vision-exp";
    const glm = shape.family === "glm";
    const mistral = shape.family === "mistral5";
    const qwen = shape.family === "qwen";
    if (mistralMtp && (!mistral || !model.mtp)) throw new Error("MTP requires Mistral 5 weights with a built-in draft block.");
    if (images.length && !v41 && !visionExp && !mistral && !qwen && shape.arch !== "glm5-next") {
        throw new Error("This language checkpoint does not support images in the browser.");
    }
    const tokenizer = qwen ? createQwenTokenizer(model) : mistral ? createMistralTokenizer(model) :
        glm ? createGlmTokenizer(model) : createFlashTokenizer(model.tokens, model.merges, v41);
    const imageRows = images.length ? new Map() : null;
    const imageSpans = [];
    const prompt = tokenizer.chat(messages, thinking, mistral ? mistralEffort : thinkLevel, { images, imageRows, imageSpans });
    if (prompt.length + maxTokens > context) {
        throw new Error(`Prompt (${prompt.length} tokens) plus generation (${maxTokens}) exceeds the ${context}-token context.`);
    }
    const decoder = qwen ? createQwenDecoder(kernels, model, imageSpans) : mistral ? createMistralDecoder(kernels, model) :
        v41 ? createDeepSeek41Decoder(kernels, model) : glm ? createGlmDecoder(kernels, model) : null;
    const states = decoder ? null : layers.map(() => createFlashLayerState());
    const visualBlocks = visionExp ? new Map(imageSpans.map((span, i) =>
        [span.start, { ...span, biases: images[i].visualBiases }])) : null;
    const draft = mistralMtp ? createMistralDraft(kernels, model) : null;
    const stats = draft ? { proposed: 0, accepted: 0, rollbacks: 0 } : null;
    let position = 0;
    let lastHidden;
    async function evaluate(id, output, stage, current, total) {
        signal?.throwIfAborted();
        const token = decoder ? await decoder.begin(id, imageRows?.get(position)) : null;
        let residual = decoder ? null : embeddingStreams(await head.vector("token_embd", id));
        for (let layer = 0; layer < layers.length; layer++) {
            signal?.throwIfAborted();
            onProgress?.({ stage, current, total, layer, layers: layers.length });
            if (decoder) {
                await decoder.block(layers[layer], token, layer, position);
            } else {
                const result = await decodeFlashBlock(kernels, layers[layer], states[layer], residual, shape, layer, id);
                residual = result.output;
            }
        }
        position++;
        if (output) {
            signal?.throwIfAborted();
            onProgress?.({ stage, current, total, layer: layers.length, layers: layers.length });
            if (draft) {
                [lastHidden] = await decoder.features([token]);
                return (await decoder.logitsRows([lastHidden]))[0];
            }
            return decoder ? decoder.logits(token) : flashLogits(kernels, head, residual, shape);
        }
    }

    async function verify(first, proposal, current) {
        signal?.throwIfAborted();
        const rows = [await decoder.begin(first), await decoder.begin(proposal)];
        for (let layer = 0; layer < layers.length; layer++) {
            signal?.throwIfAborted();
            onProgress?.({ stage: "verify", current, total: maxTokens, layer, layers: layers.length });
            await decoder.blockRows(layers[layer], rows, layer, position, true);
        }
        onProgress?.({ stage: "verify", current, total: maxTokens, layer: layers.length, layers: layers.length });
        const hidden = await decoder.features(rows);
        return { hidden, logits: await decoder.logitsRows(hidden) };
    }

    let logits;
    while (position < prompt.length) {
        if (mistral) {
            signal?.throwIfAborted();
            const first = position, end = Math.min(prompt.length, first + mistralPrefillRows);
            const rows = [];
            for (let i = first; i < end; i++) rows.push(await decoder.begin(prompt[i], imageRows?.get(i)));
            for (let layer = 0; layer < layers.length; layer++) {
                signal?.throwIfAborted();
                onProgress?.({ stage: "prefill", first: first + 1, current: end, total: prompt.length, layer, layers: layers.length });
                await decoder.blockRows(layers[layer], rows, layer, first);
            }
            position = end;
            if (end === prompt.length) {
                signal?.throwIfAborted();
                onProgress?.({ stage: "prefill", current: end, total: prompt.length, layer: layers.length, layers: layers.length });
                [lastHidden] = await decoder.features([rows.at(-1)]);
                [logits] = await decoder.logitsRows([lastHidden]);
            }
            continue;
        }
        const image = visualBlocks?.get(position);
        if (!image) {
            logits = await evaluate(prompt[position], position === prompt.length - 1, "prefill", position + 1, prompt.length);
            continue;
        }
        let residuals = Array.from({ length: image.end - image.start }, (_, i) => embeddingStreams(imageRows.get(image.start + i)));
        for (let layer = 0; layer < layers.length; layer++) {
            signal?.throwIfAborted();
            onProgress?.({ stage: "prefill", current: image.start + 1, total: prompt.length, layer, layers: layers.length });
            const rows = await decodeFlashImageBlock(kernels, layers[layer], states[layer], residuals, shape, layer,
                image.imageStart, image.biases?.[layer], signal);
            residuals = rows.map(({ output }) => output);
        }
        position = image.end;
    }
    const utf8 = new TextDecoder("utf-8", { ignoreBOM: true });
    let generated = 0;
    let reason = "length";
    let pendingId;
    const stop = (id) => tokenizer.stop ? tokenizer.stop(id) : id === tokenizer.eos;
    const sample = (row) => sampleFlashToken(row, temperature, { topP, minP, random });
    function emit(id) {
        generated++;
        onToken?.({ text: utf8.decode(tokenizer.bytes(id), { stream: true }), id, generated });
    }
    while (generated < maxTokens) {
        signal?.throwIfAborted();
        const id = pendingId ?? sample(logits);
        pendingId = undefined;
        if (stop(id)) {
            reason = "eos";
            break;
        }
        emit(id);
        if (generated === maxTokens) break;
        if (!draft) {
            logits = await evaluate(id, true, "decode", generated + 1, maxTokens);
            continue;
        }
        onProgress?.({ stage: "draft", current: generated + 1, total: maxTokens });
        const proposal = sampleFlashToken(await draft(lastHidden, id), 0);
        stats.proposed++;
        if (stop(proposal)) {
            // Verify EOS without evaluating a token that would end the sequence.
            logits = await evaluate(id, true, "decode", generated + 1, maxTokens);
            pendingId = sample(logits);
            if (pendingId === proposal) stats.accepted++;
            continue;
        }
        const pair = await verify(id, proposal, generated + 1);
        const chosen = sample(pair.logits[0]);
        const accept = chosen === proposal;
        await decoder.settlePair(position, accept);
        signal?.throwIfAborted();
        position += accept ? 2 : 1;
        if (accept) {
            stats.accepted++;
            [lastHidden, logits] = [pair.hidden[1], pair.logits[1]];
            emit(proposal);
            if (generated < maxTokens) await draft(pair.hidden[0], proposal, false);
        } else {
            stats.rollbacks++;
            lastHidden = pair.hidden[0];
            // Use the target's sampled token next; do not consume a second random draw.
            pendingId = chosen;
        }
    }
    const tail = utf8.decode();
    if (tail) onToken?.({ text: tail, generated });
    return { generated, reason, promptTokens: prompt.length, ...(stats ? { mtp: stats } : {}) };
}
