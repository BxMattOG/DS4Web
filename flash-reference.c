// Test scaffold only: the generator imports scalar primitives from this checkout's ds4.c.
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

#include "flash-reference-layout.h"

// Force the same scalar reference on both x64 and ARM hosts.
#undef __ARM_NEON
#undef __ARM_FEATURE_DOTPROD

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#define QK_K 256
#define DS4_MAYBE_UNUSED
#define DS4_NEG_INF (-1.0e30f)
#define DS4_N_HEAD_DIM WIDTH
#define DS4_N_HEAD HEADS
#define DS4_MAX_EXPERT EXPERTS
#define DS4_N_EXPERT EXPERTS
#define DS4_MAX_EXPERT_USED SELECTED
#define DS4_N_EXPERT_USED SELECTED
#define DS4_EXPERT_WEIGHT_SCALE 1.5f
#define DS4_COMPRESS_ROPE_FREQ_BASE 160000.0f
#define DS4_ROPE_FREQ_BASE 10000.0f
#define DS4_ROPE_SCALE_FACTOR 16.0f
#define DS4_ROPE_ORIG_CTX 65536
#define DS4_ROPE_YARN_BETA_FAST 32.0f
#define DS4_ROPE_YARN_BETA_SLOW 1.0f
#define ROTARY 64
#define EPS 1.0e-6f

typedef struct { unsigned char unused; } ds4_model;
typedef struct { const float *attn_sinks, *ffn_exp_probs_b; } ds4_layer_weights;
typedef struct { float *attn_score; uint32_t attn_score_cap; } ds4_cpu_decode_scratch;
#define tensor_data(model, tensor) ((void)(model), (tensor))

static void ds4_die(const char *msg) {
    fprintf(stderr, "%s\n", msg);
    exit(1);
}

static uint32_t ds4_layer_compress_ratio(uint32_t layer) {
    if (layer != 3) ds4_die("Expected V4 Flash block 3");
    return WINDOW;
}

#include "flash-reference-primitives.h"

static void read_bytes(void *dest, size_t bytes) {
    if (fread(dest, 1, bytes, stdin) != bytes) ds4_die("Incomplete native fixture input");
}

static void write_bytes(const void *source, size_t bytes) {
    if (fwrite(source, 1, bytes, stdout) != bytes) ds4_die("Could not write native fixture output");
}

static const float *vector(int id) {
    return (const float *)tensors[id].data;
}

static void project(float *out, const float *in, int id, int start, int count) {
    const fixture_tensor *tensor = &tensors[id];
    const int width = tensor->columns;
    int8_t q8[width];
    float scales[width / 32 + 1];
    block_q8_K q8k[width / QK_K + 1];
    if (tensor->type == 8) quantize_q8_0_activation(in, q8, scales, width);
    if (tensor->type == 10 || tensor->type == 16) ds4_quantize_row_q8_K(in, q8k, width);
    for (int r = 0; r < count; r++) {
        const unsigned char *packed = tensor->data + tensor->stride * (start + r);
        switch (tensor->type) {
        case 1: out[r] = dot_f16_row((const uint16_t *)packed, in, width); break;
        case 8: out[r] = dot_q8_0_row(packed, q8, scales, width, width / 32); break;
        case 10: ds4_vec_dot_q2_K_q8_K(width, &out[r], (const block_q2_K *)packed, q8k); break;
        case 16: ds4_vec_dot_iq2_xxs_q8_K(width, &out[r], (const block_iq2_xxs *)packed, q8k); break;
        default: ds4_die("Unexpected tensor type in fixture projection");
        }
    }
}

static void plain_hc(float *out, float *split, const float *input, bool ffn) {
    float norm[4 * EMBEDDING], mix[24], plain[EMBEDDING];
    rms_norm_no_weight(norm, input, 4 * EMBEDDING, EPS);
    project(mix, norm, ffn ? hc_ffn_fn : hc_attn_fn, 0, 24);
    hc_split_sinkhorn_one(split, mix, vector(ffn ? hc_ffn_scale : hc_attn_scale),
                          vector(ffn ? hc_ffn_base : hc_attn_base), 4, 20, EPS);
    hc_weighted_sum_one(plain, input, split, EMBEDDING, 4);
    rms_norm_weight(out, plain, vector(ffn ? ffn_norm : attn_norm), EMBEDDING, EPS);
}

static void cache_row(float *row, unsigned pos) {
    rope_tail_layer_inplace(row, 1, WIDTH, ROTARY, pos, 3, false);
    dsv4_fp8_kv_quantize_row_inplace_cpu(row, WIDTH, ROTARY);
    f16_round_inplace_cpu(row, WIDTH);
}

int main(void) {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    for (size_t i = 0; i < sizeof(tensors) / sizeof(tensors[0]); i++) {
        tensors[i].data = malloc(tensors[i].size);
        if (!tensors[i].data) ds4_die("Could not allocate reference tensor");
        read_bytes(tensors[i].data, tensors[i].size);
    }
    iq2xxs_signed_grid_init();
    float raw[WINDOW][WIDTH], kv[WINDOW][WIDTH], scores[WINDOW][WIDTH], comp[WIDTH];
    read_bytes(raw, sizeof(float) * (WINDOW - 1) * WIDTH);
    read_bytes(kv, sizeof(float) * (WINDOW - 1) * WIDTH);
    read_bytes(scores, sizeof(float) * (WINDOW - 1) * WIDTH);
    float all_scores[WINDOW + 1];
    ds4_cpu_decode_scratch scratch = { all_scores, WINDOW + 1 };
    const ds4_layer_weights layer = { vector(attn_sinks), vector(exp_probs_b) };
    const ds4_model model = { 0 };
    for (unsigned pos = WINDOW - 1; pos <= WINDOW; pos++) {
        float input[4 * EMBEDDING], norm[EMBEDDING], split[24], low[Q_RANK];
        float q[HEADS * WIDTH], row[WIDTH], heads[HEADS * WIDTH], grouped[GROUPS * OUT_RANK];
        float block[EMBEDDING], after_attn[4 * EMBEDDING], output[4 * EMBEDDING];
        read_bytes(input, sizeof(input));
        plain_hc(norm, split, input, false);
        project(low, norm, attn_q_a, 0, Q_RANK);
        rms_norm_weight(low, low, vector(attn_q_a_norm), Q_RANK, EPS);
        project(q, low, attn_q_b, 0, HEADS * WIDTH);
        head_rms_norm_inplace(q, HEADS, WIDTH, EPS);
        rope_tail_layer_inplace(q, HEADS, WIDTH, ROTARY, pos, 3, false);
        project(row, norm, attn_kv, 0, WIDTH);
        rms_norm_weight(row, row, vector(attn_kv_a_norm), WIDTH, EPS);
        cache_row(row, pos);
        if (pos == WINDOW) memmove(raw[0], raw[1], sizeof(raw) - sizeof(row));
        memcpy(raw[WINDOW - 1], row, sizeof(row));

        const unsigned slot = pos % WINDOW;
        project(kv[slot], norm, attn_compressor_kv, 0, WIDTH);
        project(scores[slot], norm, attn_compressor_gate, 0, WIDTH);
        const uint16_t *ape = (const uint16_t *)tensors[attn_compressor_ape].data;
        for (int i = 0; i < WIDTH; i++) scores[slot][i] += f16_to_f32(ape[slot * WIDTH + i]);
        if (slot == WINDOW - 1) {
            compressor_pool_decode_state(comp, kv[0], scores[0], WIDTH, WINDOW);
            rms_norm_weight(comp, comp, vector(attn_compressor_norm), WIDTH, EPS);
            cache_row(comp, pos - slot);
        }
        layer_attention_mixed_one_decode_scratch(heads, &model, &layer, q, raw[0],
                                                 WINDOW, comp, 1, NULL, &scratch);
        rope_tail_layer_inplace(heads, HEADS, WIDTH, ROTARY, pos, 3, true);
        for (int g = 0; g < GROUPS; g++) {
            project(grouped + g * OUT_RANK, heads + g * (HEADS / GROUPS * WIDTH),
                    attn_output_a, g * OUT_RANK, OUT_RANK);
        }
        project(block, grouped, attn_output_b, 0, EMBEDDING);
        hc_post_one(after_attn, block, input, split + 4, split + 8, EMBEDDING, 4);

        plain_hc(norm, split, after_attn, true);
        float probs[EXPERTS], weights[SELECTED], gate[HIDDEN], up[HIDDEN], mid[HIDDEN];
        int selected[SELECTED];
        project(probs, norm, ffn_gate_inp, 0, EXPERTS);
        for (int i = 0; i < EXPERTS; i++) probs[i] = sqrtf(softplus_stable(probs[i]));
        layer_topk_selected_experts_from_probs(selected, weights, &model, &layer, probs);
        memset(block, 0, sizeof(block));
        for (int i = 0; i < SELECTED; i++) {
            const int expert = selected[i];
            float down[EMBEDDING];
            project(gate, norm, ffn_gate_exps, expert * HIDDEN, HIDDEN);
            project(up, norm, ffn_up_exps, expert * HIDDEN, HIDDEN);
            swiglu(mid, gate, up, HIDDEN, 10.0f);
            for (int j = 0; j < HIDDEN; j++) mid[j] *= weights[i];
            project(down, mid, ffn_down_exps, expert * EMBEDDING, EMBEDDING);
            for (int j = 0; j < EMBEDDING; j++) block[j] += down[j];
        }
        project(gate, norm, ffn_gate_shexp, 0, HIDDEN);
        project(up, norm, ffn_up_shexp, 0, HIDDEN);
        swiglu(mid, gate, up, HIDDEN, 10.0f);
        project(norm, mid, ffn_down_shexp, 0, EMBEDDING);
        for (int i = 0; i < EMBEDDING; i++) block[i] += norm[i];
        hc_post_one(output, block, after_attn, split + 4, split + 8, EMBEDDING, 4);

        write_bytes(selected, sizeof(selected));
        write_bytes(weights, sizeof(weights));
        write_bytes(row, sizeof(row));
        write_bytes(comp, sizeof(comp));
        write_bytes(output, sizeof(output));
    }
    for (size_t i = 0; i < sizeof(tensors) / sizeof(tensors[0]); i++) free(tensors[i].data);
    return 0;
}
