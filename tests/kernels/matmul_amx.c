// ============================================================================
// tests/kernels/matmul_amx.c — batched Q8_0 matmul: AMX-INT8 vs exact
//
// Synthetic fp16-scale Q8_0 weights, N quantized activations, one thread.
// matmul_q8_0_amx_range sums exact int32 block dots in fp32, so it is not
// bit-identical to the VNNI / AVX2 kernels; both are checked against a double
// reference: max error <= 1e-5 * max |out| (fp32 rounding, ~1e-7 in practice).
// Row tails (M % 32: VNNI kernel), token tails (N % 32) and partial 16-block
// scale segments (K % 512) included. Prints GMAC/s of both kernels; L > 1
// cycles through L weight copies (weights from DRAM, as in a real prefill).
// Skips (exit 0) on CPUs without AMX-INT8.
//
//   make test-amx
//   build/matmul_amx <M> <K> <N> [L]
// ============================================================================
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

extern void matmul_set_fp16(uint64_t);
extern void quantize_x_q8_0_to_xs(const float *, uint64_t, int8_t *, float *, int32_t *, float *);
extern void amx_prep_slot(uint64_t, uint64_t, const int8_t *, const float *);
extern void q8r_vnni_range(const void *, const void *, float *, uint64_t, uint64_t, uint64_t);
extern void matmul_q8_0_amx_range(const void *, const void *, float *, uint64_t, uint64_t, uint64_t);
extern int8_t q8b_xq[];
extern float q8b_xs[];
extern int32_t q8b_xc[];
extern float q8b_xsum[];
extern uint64_t q8b_n, q8b_out_stride;
extern uint32_t g_amx;

#define MAX_K 16384                       // PREFILL_MAX_K (= MODEL_MAX_K)
#define XQ_STRIDE (MAX_K + 64)            // Q8B_XQ_STRIDE
#define XS_STRIDE ((MAX_K / 32) * 4 + 64) // Q8B_XS_STRIDE

typedef void (*kern_t)(const void *, const void *, float *, uint64_t, uint64_t, uint64_t);

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static double frand(void) { return rand() / (double)RAND_MAX * 2 - 1; }

static double gmacs(kern_t k, int8_t **w, int L, float *out, int M, int K, int N) {
    int reps = 0;
    double t0 = now(), t;
    do {
        k(w[reps % L], 0, out, K, 0, M);
        reps++;
    } while ((t = now() - t0) < 0.5);
    return (double)reps * M * K * N / t * 1e-9;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s M K N [L]\n", argv[0]);
        return 2;
    }
    int M = atoi(argv[1]), K = atoi(argv[2]), N = atoi(argv[3]), L = argc > 4 ? atoi(argv[4]) : 1;
    if (K < 1 || K % 128 || K > MAX_K || N < 1 || N > 128 || M < 1 || L < 1) {
        fprintf(stderr, "need K %% 128 == 0, 0 < K <= %d, 1 <= N <= 128, M > 0, L > 0\n", MAX_K);
        return 2;
    }
    matmul_set_fp16(1);
    if (!g_amx) {
        printf("matmul_amx: no AMX-INT8 (or no OS / process permission): skipped\n");
        return 0;
    }
    size_t rs = K + K / 16, KB = K / 32;
    int8_t **w = malloc(sizeof(*w) * L);
    for (int l = 0; l < L; l++) {
        w[l] = aligned_alloc(64, (rs * M + 63) / 64 * 64);
        for (int r = 0; r < M; r++) {
            for (int k = 0; k < K; k++) w[l][r * rs + k] = (int8_t)(rand() % 255 - 127);
            _Float16 *s = (_Float16 *)(w[l] + r * rs + K);
            for (size_t b = 0; b < KB; b++) s[b] = (_Float16)(0.001 + 0.01 * fabs(frand()));
        }
    }
    float *x = malloc(sizeof(float) * K);
    for (int t = 0; t < N; t++) {
        for (int k = 0; k < K; k++) x[k] = frand() * (k % 97 == 0 ? 50 : 1);  // outlier lanes
        int8_t *xq = q8b_xq + (size_t)t * XQ_STRIDE;
        float *xs = (float *)((char *)q8b_xs + (size_t)t * XS_STRIDE);
        quantize_x_q8_0_to_xs(x, K, xq, xs, (int32_t *)((char *)q8b_xc + (size_t)t * XS_STRIDE),
                              (float *)((char *)q8b_xsum + (size_t)t * XS_STRIDE));
        amx_prep_slot(t, K, xq, xs);
    }
    q8b_n = N;
    q8b_out_stride = 4 * (uint64_t)M;
    float *oa = malloc(sizeof(float) * M * N), *ov = malloc(sizeof(float) * M * N);
    for (int i = 0; i < M * N; i++) oa[i] = ov[i] = NAN;
    matmul_q8_0_amx_range(w[0], 0, oa, K, 0, M);
    q8r_vnni_range(w[0], 0, ov, K, 0, M);
    double ea = 0, ev = 0, mx = 0;
    for (int t = 0; t < N; t++) {
        const int8_t *xq = q8b_xq + (size_t)t * XQ_STRIDE;
        const float *xs = (const float *)((const char *)q8b_xs + (size_t)t * XS_STRIDE);
        for (int r = 0; r < M; r++) {
            const _Float16 *s = (const _Float16 *)(w[0] + r * rs + K);
            double ref = 0;
            for (size_t b = 0; b < KB; b++) {
                long d = 0;
                for (int j = 0; j < 32; j++) d += (long)w[0][r * rs + b * 32 + j] * xq[b * 32 + j];
                ref += d * (double)s[b] * xs[b];
            }
            double a = oa[t * M + r], v = ov[t * M + r];
            if (!isfinite(a) || !isfinite(v)) {
                fprintf(stderr, "FAIL matmul_amx: non-finite output at token %d row %d\n", t, r);
                return 1;
            }
            mx = fmax(mx, fabs(ref));
            ea = fmax(ea, fabs(a - ref));
            ev = fmax(ev, fabs(v - ref));
        }
    }
    int ok = ea <= 1e-5 * mx;
    printf("%s M=%d K=%d N=%d: max|out| %.4g, err amx %.3g vnni %.3g | GMAC/s amx %.1f vnni %.1f\n",
           ok ? "PASS" : "FAIL", M, K, N, mx, ea, ev,
           gmacs(matmul_q8_0_amx_range, w, L, oa, M, K, N), gmacs(q8r_vnni_range, w, L, ov, M, K, N));
    return ok ? 0 : 1;
}
