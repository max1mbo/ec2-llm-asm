// ============================================================================
// tests/kernels/attn_amx.c — AMX-BF16 batched attention vs a double reference
//
// attn_amx_group: causal attention of 2 query heads (one KV head, head_dim
// 128) for nq tokens at positions pos .. pos + nq - 1 over keys 0 .. pos + b.
// Q / K / P / V are rounded to bf16 (fp32 accumulation), so the check is
// max |err| <= 2e-2 * max |out| (bf16: 8 mantissa bits; ~3e-3 in practice).
// Prints the kernel's GMAC/s (QK and PV: 2 * 128 MACs per query and key).
// Skips (exit 0) on CPUs without AMX-BF16 / AVX512-BF16.
//
//   make test-attn-amx
//   build/attn_amx <nq> <pos>
// ============================================================================
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define D 128
#define ATTA_SCR 73728
#define KV_BLOCK_TOKENS 32

extern void matmul_set_fp16(uint64_t);
extern void (*g_attn_amx_fn)(const void *);

typedef struct {
    const float *q;
    uint64_t qs;
    float *out;
    uint64_t os;
    uint64_t k_offset, v_offset;
    uint64_t nq, pos;
    float scale;
    uint32_t pad;
    void *scr;
    const void *const *kv_table;
} params_t;

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static double frand(void) { return rand() / (double)RAND_MAX * 2 - 1; }

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s nq pos\n", argv[0]);
        return 2;
    }
    int nq = atoi(argv[1]), pos = atoi(argv[2]);
    if (nq < 1 || nq > 32 || pos < 0) {
        fprintf(stderr, "nq 1..32, pos >= 0\n");
        return 2;
    }
    matmul_set_fp16(1); // the detection needs the fp16-scale weight format
    if (!g_attn_amx_fn) {
        printf("SKIP attn_amx: no AMX-BF16 / AVX512-BF16\n");
        return 0;
    }
    int keys = pos + nq;
    int qrow = 2 * D + 64, orow = 2 * D + 32; // token strides in floats
    float *q = aligned_alloc(64, sizeof(float) * qrow * 32);
    float *out = aligned_alloc(64, sizeof(float) * orow * 32);
    float *k = aligned_alloc(64, sizeof(float) * D * (keys + 32));
    float *v = aligned_alloc(64, sizeof(float) * D * (keys + 32));
    void *scr = aligned_alloc(64, ATTA_SCR);
    srand(nq * 7919 + pos);
    for (int i = 0; i < qrow * 32; i++) q[i] = frand() * 2;
    for (int i = 0; i < D * (keys + 32); i++) {
        k[i] = frand() * 2;
        v[i] = frand();
    }
    // stale garbage past the last key must not matter
    for (int i = D * keys; i < D * (keys + 32); i++) k[i] = v[i] = NAN;
    memset(out, 0, sizeof(float) * orow * 32);
    float scale = 1.0f / sqrtf(D);
    // Use nonzero head offsets and pages in reverse order. The kernel may
    // only read the valid rows of the last page.
    const int blocks = (keys + KV_BLOCK_TOKENS - 1) / KV_BLOCK_TOKENS;
    const size_t block_bytes = KV_BLOCK_TOKENS * D * sizeof(float);
    unsigned char *pages = malloc(blocks * 3 * block_bytes);
    const void **kv_table = malloc(blocks * sizeof(*kv_table));
    for (int block = 0; block < blocks; block++) {
        unsigned char *page = pages + (blocks - 1 - block) * 3 * block_bytes;
        kv_table[block] = page;
        memcpy(page + block_bytes, k + block * KV_BLOCK_TOKENS * D, block_bytes);
        memcpy(page + 2 * block_bytes, v + block * KV_BLOCK_TOKENS * D, block_bytes);
    }
    params_t p = {q, qrow * 4, out, orow * 4, block_bytes, 2 * block_bytes,
                  nq, pos, scale, 0, scr, kv_table};
    g_attn_amx_fn(&p);
    double maxref = 0, maxerr = 0;
    double *s = malloc(sizeof(double) * keys);
    for (int b = 0; b < nq; b++)
        for (int h = 0; h < 2; h++) {
            const float *qq = q + b * qrow + h * D;
            int n = pos + b + 1;
            double m = -1e300, l = 0;
            for (int t = 0; t < n; t++) {
                double d = 0;
                for (int i = 0; i < D; i++) d += (double)qq[i] * k[t * D + i];
                s[t] = d * scale;
                if (s[t] > m) m = s[t];
            }
            for (int t = 0; t < n; t++) l += s[t] = exp(s[t] - m);
            for (int i = 0; i < D; i++) {
                double o = 0;
                for (int t = 0; t < n; t++) o += s[t] * v[t * D + i];
                o /= l;
                double e = fabs(o - out[b * orow + h * D + i]);
                if (!isfinite(e)) {
                    fprintf(stderr, "FAIL attn_amx: non-finite output at token %d head %d dim %d\n", b, h, i);
                    return 1;
                }
                if (e > maxerr) maxerr = e;
                if (fabs(o) > maxref) maxref = fabs(o);
            }
        }
    int ok = maxerr <= 2e-2 * maxref;
    // speed: the same job repeated
    int reps = 0;
    double t0 = now(), t;
    do {
        g_attn_amx_fn(&p);
        reps++;
    } while ((t = now() - t0) < 0.3);
    double macs = 0;
    for (int b = 0; b < nq; b++) macs += 2.0 * 2 * D * (pos + b + 1);
    printf("%s attn_amx nq=%d pos=%d: max|err| %.3g (max|out| %.3g, rel %.2g), %.1f GMAC/s\n",
           ok ? "PASS" : "FAIL", nq, pos, maxerr, maxref, maxerr / maxref, macs * reps / t * 1e-9);
    return ok ? 0 : 1;
}
