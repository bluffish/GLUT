// Batch-small (decode) CPU kernels, all written the same way: OpenMP over output
// columns/rows, inner loops left to gcc's AVX-512 auto-vectorizer.
//   lut_fwd : y = r * sum_c s_c * Tq[c, code_c(x), :] + bias   (int8 tables, L-dim prototypes)
//   bf16_fwd: y = W x                                           (W bf16 [m, d])
//   qk_fwd  : y = sum_g s_g (sum_i q_i x_i - z_g sum_i x_i)     (k-bit codes, group g, fp16 s/z)
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <float.h>
#include <immintrin.h>
#include <omp.h>

#define MAXN 16

static inline float h2f(uint16_t h) { return _cvtsh_ss(h); }

// codes[n*C + c]
void lut_encode(const float *x, int N, int C, int K, int L, const float *P, const float *Pn,
                int32_t *codes) {
    #pragma omp parallel for collapse(2) schedule(static)
    for (int n = 0; n < N; n++)
        for (int c = 0; c < C; c++) {
            const float *xc = x + (size_t)n * C * L + (size_t)c * L;
            const float *Pc = P + (size_t)c * K * L;
            float best = FLT_MAX; int bk = 0;
            for (int k = 0; k < K; k++) {
                float dot = 0.f;
                for (int l = 0; l < L; l++) dot += xc[l] * Pc[k * L + l];
                float dd = Pn[c * K + k] - 2.f * dot;
                if (dd < best) { best = dd; bk = k; }
            }
            codes[(size_t)n * C + c] = bk;
        }
}

void lut_fwd(const float *x, int N, int C, int K, int L, int m,
             const float *P, const float *Pn, const int8_t *Tq, const float *s,
             const float *r, const float *bias, float *y, int32_t *codes) {
    lut_encode(x, N, C, K, L, P, Pn, codes);
    const int B = 128;                       // column block per task (m=1024 -> 8 tasks)
    int nb = (m + B - 1) / B;
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < nb; b++) {
        int j0 = b * B, w = (m - j0 < B) ? m - j0 : B;
        float acc[MAXN][128];
        for (int n = 0; n < N; n++) memset(acc[n], 0, sizeof(float) * w);
        for (int c = 0; c < C; c++) {
            float sc = s[c];
            for (int n = 0; n < N; n++) {
                const int8_t *row = Tq + ((size_t)c * K + codes[(size_t)n * C + c]) * m + j0;
                float *a = acc[n];
                #pragma omp simd
                for (int j = 0; j < w; j++) a[j] += sc * (float)row[j];
            }
        }
        for (int n = 0; n < N; n++)
            for (int j = 0; j < w; j++)
                y[(size_t)n * m + j0 + j] = acc[n][j] * r[j0 + j] + (bias ? bias[j0 + j] : 0.f);
    }
}

void bf16_fwd(const float *x, int N, int d, int m, const uint16_t *W, float *y) {
    #pragma omp parallel for schedule(static)
    for (int j = 0; j < m; j++) {
        const uint16_t *wr = W + (size_t)j * d;
        for (int n = 0; n < N; n++) {
            const float *xn = x + (size_t)n * d;
            float a = 0.f;
            #pragma omp simd reduction(+:a)
            for (int i = 0; i < d; i++) {
                uint32_t u = (uint32_t)wr[i] << 16; float wf; memcpy(&wf, &u, 4);
                a += wf * xn[i];
            }
            y[(size_t)n * m + j] = a;
        }
    }
}

// Codes packed per group of g weights, "planar": byte t of a group (t < g*bits/8)
// holds elements t + k*(g*bits/8) for k = 0 .. 8/bits-1, in bit slots k*bits.
void qk_fwd(const float *x, int N, int d, int m, int bits, int g, const uint8_t *Q,
            const uint16_t *S, const uint16_t *Z, float *y) {
    int G = d / g, gb = g * bits / 8, per = 8 / bits, mask = (1 << bits) - 1;
    float *xs = malloc(sizeof(float) * N * G);
    for (int n = 0; n < N; n++)
        for (int q = 0; q < G; q++) {
            float a = 0.f;
            for (int i = 0; i < g; i++) a += x[(size_t)n * d + q * g + i];
            xs[n * G + q] = a;
        }
    #pragma omp parallel for schedule(static)
    for (int j = 0; j < m; j++) {
        const uint8_t *qr = Q + (size_t)j * G * gb;
        float tot[MAXN] = {0};
        float wq[512];
        for (int q = 0; q < G; q++) {
            const uint8_t *qb = qr + (size_t)q * gb;
            for (int k = 0; k < per; k++) {
                int sh = k * bits;
                #pragma omp simd
                for (int t = 0; t < gb; t++) wq[k * gb + t] = (float)((qb[t] >> sh) & mask);
            }
            float sc = h2f(S[(size_t)j * G + q]), z = h2f(Z[(size_t)j * G + q]);
            for (int n = 0; n < N; n++) {
                const float *xg = x + (size_t)n * d + q * g;
                float a = 0.f;
                #pragma omp simd reduction(+:a)
                for (int i = 0; i < g; i++) a += wq[i] * xg[i];
                tot[n] += sc * (a - z * xs[n * G + q]);
            }
        }
        for (int n = 0; n < N; n++) y[(size_t)n * m + j] = tot[n];
    }
    free(xs);
}

void set_threads(int t) { omp_set_num_threads(t); }
