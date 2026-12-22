export const maxImageSide = 16384;
export const maxImagePixels = 64 * 1024 * 1024;
const maxImageBytes = 64 * 1024 * 1024;

function checkImageSize(width, height) {
    if (!Number.isSafeInteger(width) || !Number.isSafeInteger(height) || width < 1 || height < 1 ||
        width > maxImageSide || height > maxImageSide || width * height > maxImagePixels) {
        throw new Error("Image dimensions exceed the browser engine's limits.");
    }
}

export function checkRgbaImage({ width, height, rgba }) {
    checkImageSize(width, height);
    if (!(rgba instanceof Uint8ClampedArray) || rgba.length !== width * height * 4) throw new Error("Invalid RGBA image data.");
}

export function merge2x2Coordinates(row, cols) {
    const window = Math.floor(row / 4);
    return [2 * Math.floor(window / (cols / 2)) + ((row >> 1) & 1), 2 * (window % (cols / 2)) + (row & 1)];
}

export async function readLocalImage(file) {
    if (!file?.size || file.size > maxImageBytes) throw new Error("Select a nonempty image no larger than 64 MiB.");
    if (typeof createImageBitmap !== "function" || typeof OffscreenCanvas !== "function") {
        throw new Error("This browser does not support local image decoding in the inference worker.");
    }
    const bitmap = await createImageBitmap(file, { colorSpaceConversion: "none", imageOrientation: "none" });
    try {
        const { width, height } = bitmap;
        checkImageSize(width, height);
        const context = new OffscreenCanvas(width, height).getContext("2d", { willReadFrequently: true });
        if (!context) throw new Error("The browser could not allocate an image canvas.");
        context.drawImage(bitmap, 0, 0);
        return { width, height, rgba: context.getImageData(0, 0, width, height).data };
    } finally {
        bitmap.close();
    }
}

function cubic(x) {
    x = Math.abs(x);
    if (x < 1) return (1.5 * x - 2.5) * x * x + 1;
    if (x < 2) return ((-0.5 * x + 2.5) * x - 4) * x + 2;
    return 0;
}

export function resizeRgbBicubic({ width, height, rgba }, outWidth, outHeight) {
    checkImageSize(outWidth, outHeight);
    const rgb = new Uint8Array(outWidth * outHeight * 3);
    if (width === outWidth && height === outHeight) {
        for (let i = 0, p = 0; i < rgba.length; i += 4, p += 3) {
            rgb[p] = rgba[i];
            rgb[p + 1] = rgba[i + 1];
            rgb[p + 2] = rgba[i + 2];
        }
        return rgb;
    }
    const samples = (size, target) => {
        const scale = size / target, filter = 1 / Math.max(1, scale), support = 2 / filter;
        return Array.from({ length: target }, (_, i) => {
            const center = scale * (i + 0.5);
            const start = Math.max(0, Math.trunc(center - support + 0.5));
            const end = Math.min(size, Math.trunc(center + support + 0.5));
            return { start, weights: Float64Array.from({ length: end - start }, (_, j) =>
                cubic((start + j + 0.5 - center) * filter)) };
        });
    };
    const xs = samples(width, outWidth), ys = samples(height, outHeight);
    const u8 = (x) => Math.max(0, Math.min(255, Math.round(x)));
    for (const [y, v] of ys.entries()) {
        for (const [x, h] of xs.entries()) {
            let r = 0, g = 0, b = 0, sum = 0;
            for (let dy = 0; dy < v.weights.length; dy++) {
                const row = ((v.start + dy) * width + h.start) * 4;
                for (let dx = 0; dx < h.weights.length; dx++) {
                    const w = h.weights[dx] * v.weights[dy], i = row + dx * 4;
                    r += rgba[i] * w;
                    g += rgba[i + 1] * w;
                    b += rgba[i + 2] * w;
                    sum += w;
                }
            }
            const i = (y * outWidth + x) * 3;
            rgb[i] = u8(r / sum);
            rgb[i + 1] = u8(g / sum);
            rgb[i + 2] = u8(b / sum);
        }
    }
    return rgb;
}
