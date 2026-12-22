import { gemmaImageSize } from "./gemma4-media.js";
import { maxImagePixels, maxImageSide } from "./vision-image.js";

export async function readGemmaAudioFile(file, signal) {
    if (!file.size || file.size > 32 * 1024 ** 2) throw new Error("Select a nonempty audio file no larger than 32 MiB.");
    if (typeof OfflineAudioContext !== "function") throw new Error("Local audio decoding is not available in this browser.");
    const audio = document.createElement("audio"), url = URL.createObjectURL(file);
    audio.preload = "metadata";
    try {
        const loaded = waitFor(audio, "loadedmetadata", signal);
        audio.src = url;
        await loaded;
        if (!(audio.duration > 0 && audio.duration <= 30)) throw new Error("Gemma audio clips must be at most 30 seconds.");
    } finally {
        audio.removeAttribute("src");
        audio.load();
        URL.revokeObjectURL(url);
    }
    const context = new OfflineAudioContext(1, 1, 16000);
    const buffer = await context.decodeAudioData(await file.arrayBuffer());
    signal.throwIfAborted();
    if (!buffer.length || buffer.length > 480000) throw new Error("Gemma audio clips must be at most 30 seconds.");
    const mono = new Float32Array(buffer.length);
    for (let c = 0; c < buffer.numberOfChannels; c++) {
        const channel = buffer.getChannelData(c);
        for (let i = 0; i < mono.length; i++) mono[i] += channel[i] / buffer.numberOfChannels;
    }
    return mono;
}

function waitFor(media, event, parentSignal) {
    const signal = AbortSignal.any([parentSignal, AbortSignal.timeout(15000)]);
    return new Promise((resolve, reject) => {
        function cleanup() {
            media.removeEventListener(event, ready);
            media.removeEventListener("error", error);
            signal.removeEventListener("abort", aborted);
        }
        function ready() { cleanup(); resolve(); }
        function error() { cleanup(); reject(new Error(`This browser could not decode the local ${media.localName}.`)); }
        function aborted() { cleanup(); reject(signal.reason); }
        if (signal.aborted) return aborted();
        media.addEventListener(event, ready);
        media.addEventListener("error", error);
        signal.addEventListener("abort", aborted);
    });
}

export async function readGemmaVideoFile(file, signal, onProgress) {
    if (!file.size || file.size > 128 * 1024 ** 2) throw new Error("Select a nonempty video file no larger than 128 MiB.");
    const video = document.createElement("video"), objectUrl = URL.createObjectURL(file);
    video.preload = "auto";
    video.muted = true;
    try {
        const loaded = waitFor(video, "loadeddata", signal);
        video.src = objectUrl;
        await loaded;
        const { videoWidth: w, videoHeight: h, duration } = video;
        if (!w || !h || w > maxImageSide || h > maxImageSide || w * h > maxImagePixels ||
            !Number.isFinite(duration) || duration <= 0) throw new Error("Video dimensions or duration are not supported.");
        const count = Math.min(32, Math.max(1, Math.ceil(duration)));
        const [width, height] = gemmaImageSize(w, h, 48, 70);
        const canvas = document.createElement("canvas");
        canvas.width = width;
        canvas.height = height;
        const ctx = canvas.getContext("2d", { willReadFrequently: true });
        if (!ctx) throw new Error("Could not allocate a video frame canvas.");
        ctx.imageSmoothingQuality = "high";
        const frames = [];
        for (let i = 0; i < count; i++) {
            signal.throwIfAborted();
            const timestamp = i * duration / count;
            if (Math.abs(video.currentTime - timestamp) > 0.001) {
                const seeked = waitFor(video, "seeked", signal);
                video.currentTime = timestamp;
                await seeked;
            }
            ctx.drawImage(video, 0, 0, width, height);
            frames.push({ timestamp, image: { width, height, rgba: ctx.getImageData(0, 0, width, height).data } });
            onProgress?.(i + 1, count);
        }
        return frames;
    } finally {
        video.removeAttribute("src");
        video.load();
        URL.revokeObjectURL(objectUrl);
    }
}
