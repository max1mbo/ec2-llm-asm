// ============================================================================
// tests/kernels/matmul_vnni.c — batched Q8_0 matmul: AVX512-VNNI vs AVX2
//
// Synthetic fp16-scale Q8_0 weights, N quantized activations, one thread.
// Checks that matmul_q8_0_vnni_range is bit-identical to
// matmul_q8_0_batch_range (odd row counts and N % 4 tails included) and
// prints GMAC/s for both. L > 1 cycles through L weight copies so that the
// weights come from DRAM, as in a real prefill.
//
//   make test-vnni
//   build/matmul_vnni <M> <K> <N> [L]
// ============================================================================
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

extern void matmul_set_fp16(uint64_t);
extern uint32_t matmul_detect_vnni(void);
extern void quantize_x_q8_0_to(const float *, uint64_t, int8_t *, float *);
extern void q8b_prep_slot(uint64_t, uint64_t);
extern void matmul_q8_0_batch_range(const void *, const void *, float *, uint64_t, uint64_t, uint64_t);
extern void matmul_q8_0_vnni_range(const void *, const void *, float *, uint64_t, uint64_t, uint64_t);
extern int8_t q8b_xq[];
extern float q8b_xs[];
extern uint64_t q8b_n, q8b_out_stride;

#define MAX_K 16384                     // PREFILL_MAX_K (= MODEL_MAX_K)
#define MAX_N 128                      // PREFILL_BATCH_MAX (Q8B_MAX_N)
#define XQ_STRIDE (MAX_K + 64)         // Q8B_XQ_STRIDE
#define XS_STRIDE ((MAX_K / 32) * 4 + 64) // Q8B_XS_STRIDE

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

typedef void (*kern_t)(const void *, const void *, float *, uint64_t, uint64_t, uint64_t);

static double run(kern_t k, const uint8_t *W, size_t mat, int L, float *o, int M, int K) {
    double best = 1e9;
    for (int it = 0; it < 5; it++) {
        double t = now();
        for (int l = 0; l < L; l++) k(W + (size_t)l * mat, 0, o, K, 0, M);
        t = now() - t;
        if (t < best) best = t;
    }
    return best;
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s M K N [L]\n", argv[0]); return 2; }
    int M = atoi(argv[1]), K = atoi(argv[2]), N = atoi(argv[3]), L = argc > 4 ? atoi(argv[4]) : 1;
    if (K % 128 || K > MAX_K || N < 1 || N > MAX_N) { fprintf(stderr, "need K %% 128 == 0, K <= 16384, 1 <= N <= 128\n"); return 2; }
    size_t rs = K + K / 16, mat = (size_t)M * rs;
    uint8_t *W = aligned_alloc(64, (mat * L + 63) & ~(size_t)63);
    srand(1);
    for (size_t i = 0; i < mat * L; i++) { int8_t v = rand(); W[i] = v == -128 ? 0x81 : (uint8_t)v; }
    for (size_t r = 0; r < (size_t)M * L; r++)
        for (int b = 0; b < K / 32; b++) { uint16_t h = 0x2000 + (rand() & 0x3ff); memcpy(W + r * rs + K + 2 * b, &h, 2); }

    matmul_set_fp16(1);
    if (!matmul_detect_vnni()) { printf("SKIP: no AVX512-VNNI\n"); return 0; }
    float *x = malloc(4 * (size_t)K);
    for (int b = 0; b < N; b++) {
        for (int k = 0; k < K; k++) x[k] = (rand() / (float)RAND_MAX - 0.5f) * (1 + b);
        quantize_x_q8_0_to(x, K, q8b_xq + (size_t)b * XQ_STRIDE, (float *)((char *)q8b_xs + (size_t)b * XS_STRIDE));
        q8b_prep_slot(b, K);
    }
    q8b_n = N;
    q8b_out_stride = 4 * (uint64_t)M;
    float *o1 = aligned_alloc(64, 4 * (size_t)M * N), *o2 = aligned_alloc(64, 4 * (size_t)M * N);
    double t1 = run(matmul_q8_0_batch_range, W, mat, L, o1, M, K);
    double t2 = run(matmul_q8_0_vnni_range, W, mat, L, o2, M, K);
    double mac = (double)M * K * N * L;
    int diff = 0;
    for (size_t i = 0; i < (size_t)M * N; i++) diff += memcmp(o1 + i, o2 + i, 4) != 0;
    printf("M=%d K=%d N=%d L=%d  avx2 %.1f GMAC/s  vnni %.1f GMAC/s  (x%.2f)  %s\n", M, K, N, L,
           mac / t1 * 1e-9, mac / t2 * 1e-9, t1 / t2, diff ? "MISMATCH" : "bit-identical");
    return diff != 0;
}
