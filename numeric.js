export function roundEven(value) {
    const floor = Math.floor(value);
    const fraction = value - floor;
    return floor + Number(fraction > 0.5 || (fraction === 0.5 && (floor & 1) !== 0));
}

export function decodeHalf(bits) {
    const sign = (bits & 0x8000) ? -1 : 1;
    const exponent = (bits >> 10) & 31;
    const fraction = bits & 1023;
    if (exponent === 31) return fraction ? NaN : sign * Infinity;
    return sign * (exponent === 0 ? fraction * 2 ** -24 : (1024 + fraction) * 2 ** (exponent - 25));
}

export function encodeHalf(value) {
    const sign = value < 0 || Object.is(value, -0) ? 0x8000 : 0;
    const abs = Math.abs(value);
    if (Number.isNaN(abs)) return 0x7e00;
    if (abs >= 65520) return sign | 0x7c00;
    if (abs < 2 ** -14) return sign | roundEven(abs * 2 ** 24);
    const exponent = Math.floor(Math.log2(abs));
    return sign | (((exponent + 15) << 10) + roundEven((abs / 2 ** exponent - 1) * 1024));
}

const floatBits = new Float32Array(1);
const uintBits = new Uint32Array(floatBits.buffer);

export function bf16(value) {
    floatBits[0] = value;
    const bits = uintBits[0];
    if ((bits & 0x7f800000) === 0x7f800000) return floatBits[0];
    uintBits[0] = (bits + 0x7fff + ((bits >>> 16) & 1)) & 0xffff0000;
    return floatBits[0];
}

export function gelu(x, tanh = false) {
    if (tanh) return 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x ** 3)));
    const z = x / Math.SQRT2;
    // erfc approximation, max absolute error 1.5e-7; avoid cancellation for negative x.
    const t = 1 / (1 + 0.3275911 * Math.abs(z));
    const tail = Math.exp(-z * z) * t * (0.254829592 + t * (-0.284496736 +
        t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    return 0.5 * x * (x < 0 ? tail : 2 - tail);
}
