// Second set of batch-small CPU kernels (kernels.c is the first).
//
// lut2_fwd   The lookup projection, rewritten around three changes:
//            1. Integer accumulation. All codebooks of a projection share one table step up to a
//               power of two (xlib.quant_parts, pow2), so rows are added as int16 and shifted;
//               there is no multiply and no int->float conversion per table entry. The only
//               multiplies left are one per output column (the column scale) and the encoder's.
//            2. Whole rows per thread. Each thread owns a range of codebooks and reads its rows end
//               to end, prefetching the rows it will read next (the codes are known in advance),
//               instead of every thread reading a 128-byte piece of every row.
//            3. Encode and gather in one parallel region; optionally skip the encode and reuse the
//               codes of a projection with the same input and prototypes (q/k/v, gate/up).
// pqhead_*   Product-quantized output head: per-query uint8 tables, a scan of 4-bit codes over the
//            vocabulary (pshufb, 32 tokens per instruction), top-k by histogram, exact rescoring.
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>
#include <float.h>
#include <immintrin.h>
#include <omp.h>
#include <sys/mman.h>

#define MAXM 8192
#define MAXK 64

void *huge_alloc(size_t n) {            // 2 MB aligned, transparent huge pages requested
    size_t a = (size_t)2 << 20;
    n = (n + a - 1) / a * a;
    void *p = aligned_alloc(a, n);
    if (p) madvise(p, n, MADV_HUGEPAGE);
    return p;
}

void huge_free(void *p) { free(p); }

// y[n, j] = scale[j] * sum_c (Tq[c, code[n, c], j] << sh[c]) + bias[j]
// Pt [C][L][K] = -2 * prototypes (transposed), Pn [C][K] = squared prototype norms.
// ord: codebooks sorted by shift; pf: prefetch distance in rows (0 = off); encode: compute codes.
static int32_t *g_acc = NULL;
static size_t g_acc_n = 0;

void lut2_fwd(const float *x, int N, int C, int K, int L, int m,
              const float *Pt, const float *Pn, const int8_t *Tq,
              const int32_t *ord, const int32_t *sh, const float *scale, const float *bias,
              float *y, int32_t *codes, int encode, int pf) {
    size_t need = (size_t)omp_get_max_threads() * N * m;
    if (need > g_acc_n) {                         // per-thread partial sums, kept between calls
        free(g_acc);
        g_acc = (int32_t *)aligned_alloc(64, (need * sizeof(int32_t) + 63) / 64 * 64);
        g_acc_n = need;
    }
    int32_t *acc = g_acc;
    int Tused = 1;
    #pragma omp parallel
    {
        int t = omp_get_thread_num(), T = omp_get_num_threads();
        if (t == 0) Tused = T;
        int i0 = (int)((long)C * t / T), i1 = (int)((long)C * (t + 1) / T);
        if (encode) {
            for (int n = 0; n < N; n++)
                for (int i = i0; i < i1; i++) {
                    int c = ord[i];
                    const float *xc = x + (size_t)n * C * L + (size_t)c * L;
                    const float *pt = Pt + (size_t)c * L * K;
                    float dd[MAXK];
                    for (int k = 0; k < K; k++) dd[k] = Pn[(size_t)c * K + k];
                    for (int l = 0; l < L; l++) {
                        float xl = xc[l];
                        #pragma omp simd
                        for (int k = 0; k < K; k++) dd[k] += xl * pt[l * K + k];
                    }
                    int bk = 0; float best = dd[0];
                    for (int k = 1; k < K; k++) if (dd[k] < best) { best = dd[k]; bk = k; }
                    codes[(size_t)n * C + c] = bk;
                }
        }
        int16_t a16[MAXM] __attribute__((aligned(64)));
        for (int n = 0; n < N; n++) {
            int32_t *a32 = acc + ((size_t)t * N + n) * m;
            const int32_t *cd = codes + (size_t)n * C;
            memset(a32, 0, sizeof(int32_t) * m);
            int i = i0;
            while (i < i1) {
                int s = sh[ord[i]], cnt = 0;
                memset(a16, 0, sizeof(int16_t) * m);
                for (; i < i1 && sh[ord[i]] == s && cnt < 255; i++, cnt++) {   // 255 * 128 fits int16
                    int c = ord[i];
                    const int8_t *row = Tq + ((size_t)c * K + cd[c]) * m;
                    if (pf && i + pf < i1) {
                        int c2 = ord[i + pf];
                        const char *r2 = (const char *)(Tq + ((size_t)c2 * K + cd[c2]) * m);
                        for (int o = 0; o < m; o += 64) _mm_prefetch(r2 + o, _MM_HINT_T0);
                    }
                    #pragma omp simd
                    for (int j = 0; j < m; j++) a16[j] += row[j];
                }
                #pragma omp simd
                for (int j = 0; j < m; j++) a32[j] += (int32_t)a16[j] << s;
            }
        }
    }
    for (int n = 0; n < N; n++) {
        int32_t *a0 = acc + (size_t)n * m;
        for (int t = 1; t < Tused; t++) {
            const int32_t *at = acc + ((size_t)t * N + n) * m;
            #pragma omp simd
            for (int j = 0; j < m; j++) a0[j] += at[j];
        }
        float *yn = y + (size_t)n * m;
        if (bias) {
            #pragma omp simd
            for (int j = 0; j < m; j++) yn[j] = (float)a0[j] * scale[j] + bias[j];
        } else {
            #pragma omp simd
            for (int j = 0; j < m; j++) yn[j] = (float)a0[j] * scale[j];
        }
    }
}

// The same layout (whole rows per thread, prefetch, optional code reuse) with the original table
// format: any per-codebook step s[c], float accumulation. y = r[j] * sum_c s[c] * Tq[c, code, j] + bias.
static float *g_accf = NULL;
static size_t g_accf_n = 0;

void lut2f_fwd(const float *x, int N, int C, int K, int L, int m,
               const float *Pt, const float *Pn, const int8_t *Tq,
               const float *s, const float *r, const float *bias,
               float *y, int32_t *codes, int encode, int pf) {
    size_t need = (size_t)omp_get_max_threads() * N * m;
    if (need > g_accf_n) {
        free(g_accf);
        g_accf = (float *)aligned_alloc(64, (need * sizeof(float) + 63) / 64 * 64);
        g_accf_n = need;
    }
    float *acc = g_accf;
    int Tused = 1;
    #pragma omp parallel
    {
        int t = omp_get_thread_num(), T = omp_get_num_threads();
        if (t == 0) Tused = T;
        int c0 = (int)((long)C * t / T), c1 = (int)((long)C * (t + 1) / T);
        if (encode) {
            for (int n = 0; n < N; n++)
                for (int c = c0; c < c1; c++) {
                    const float *xc = x + (size_t)n * C * L + (size_t)c * L;
                    const float *pt = Pt + (size_t)c * L * K;
                    float dd[MAXK];
                    for (int k = 0; k < K; k++) dd[k] = Pn[(size_t)c * K + k];
                    for (int l = 0; l < L; l++) {
                        float xl = xc[l];
                        #pragma omp simd
                        for (int k = 0; k < K; k++) dd[k] += xl * pt[l * K + k];
                    }
                    int bk = 0; float best = dd[0];
                    for (int k = 1; k < K; k++) if (dd[k] < best) { best = dd[k]; bk = k; }
                    codes[(size_t)n * C + c] = bk;
                }
        }
        for (int n = 0; n < N; n++) {
            float *a = acc + ((size_t)t * N + n) * m;
            const int32_t *cd = codes + (size_t)n * C;
            memset(a, 0, sizeof(float) * m);
            for (int c = c0; c < c1; c++) {
                const int8_t *row = Tq + ((size_t)c * K + cd[c]) * m;
                if (pf && c + pf < c1) {
                    const char *r2 = (const char *)(Tq + ((size_t)(c + pf) * K + cd[c + pf]) * m);
                    for (int o = 0; o < m; o += 64) _mm_prefetch(r2 + o, _MM_HINT_T0);
                }
                float sc = s[c];
                #pragma omp simd
                for (int j = 0; j < m; j++) a[j] += sc * (float)row[j];
            }
        }
    }
    for (int n = 0; n < N; n++) {
        float *a0 = acc + (size_t)n * m;
        for (int t = 1; t < Tused; t++) {
            const float *at = acc + ((size_t)t * N + n) * m;
            #pragma omp simd
            for (int j = 0; j < m; j++) a0[j] += at[j];
        }
        float *yn = y + (size_t)n * m;
        #pragma omp simd
        for (int j = 0; j < m; j++) yn[j] = a0[j] * r[j] + (bias ? bias[j] : 0.f);
    }
}

// ---------------------------------------------------------------- product-quantized output head
// lut8[c][k] = round((<h_c / scale_c, P[c][k]> - min_k) * qs), one step qs for all chunks, chosen so
// that an entry fits uint8 and a sum over the C chunks fits uint16 (same rule as vocab/pq.py).
void pqhead_lut(const float *h, int C, int L, const float *P, const float *scale, uint8_t *lut8) {
    float *lut = (float *)malloc(sizeof(float) * C * 16);
    float maxr = 0.f, sumr = 0.f;
    for (int c = 0; c < C; c++) {
        float hs[16];
        for (int l = 0; l < L; l++) hs[l] = scale ? h[c * L + l] / scale[c * L + l] : h[c * L + l];
        float lo = FLT_MAX, hi = -FLT_MAX;
        for (int k = 0; k < 16; k++) {
            float a = 0.f;
            for (int l = 0; l < L; l++) a += hs[l] * P[((size_t)c * 16 + k) * L + l];
            lut[c * 16 + k] = a;
            if (a < lo) lo = a;
            if (a > hi) hi = a;
        }
        for (int k = 0; k < 16; k++) lut[c * 16 + k] -= lo;
        float r = hi - lo;
        if (r > maxr) maxr = r;
        sumr += r;
    }
    float q1 = 255.f / (maxr > 1e-30f ? maxr : 1e-30f), q2 = (65535.f - C) / (sumr > 1e-30f ? sumr : 1e-30f);
    float qs = q1 < q2 ? q1 : q2;
    for (int i = 0; i < C * 16; i++) {
        float v = floorf(lut[i] * qs + 0.5f);
        lut8[i] = (uint8_t)(v > 255.f ? 255.f : v);
    }
    free(lut);
}

// codes [nb][C/2][32]: byte i of pair p in block b = code(32b+i, 2p) | code(32b+i, 2p+1) << 4.
// score [nb*32] uint16 = sum_c lut8[c][code(v, c)].
void pqhead_scan(const uint8_t *codes, int nb, int C, const uint8_t *lut8, uint16_t *score) {
    int np = C / 2;
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < nb; b++) {
        const uint8_t *cb = codes + (size_t)b * np * 32;
        const __m256i m4 = _mm256_set1_epi8(0x0F), z = _mm256_setzero_si256();
        __m256i a0 = z, a1 = z;      // a0: tokens 0-7 and 16-23, a1: tokens 8-15 and 24-31
        for (int p = 0; p < np; p++) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(cb + (size_t)p * 32));
            __m256i lo = _mm256_and_si256(v, m4);
            __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m4);
            __m256i l0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(lut8 + (size_t)p * 32)));
            __m256i l1 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(lut8 + (size_t)p * 32 + 16)));
            __m256i r0 = _mm256_shuffle_epi8(l0, lo), r1 = _mm256_shuffle_epi8(l1, hi);
            a0 = _mm256_add_epi16(a0, _mm256_add_epi16(_mm256_unpacklo_epi8(r0, z), _mm256_unpacklo_epi8(r1, z)));
            a1 = _mm256_add_epi16(a1, _mm256_add_epi16(_mm256_unpackhi_epi8(r0, z), _mm256_unpackhi_epi8(r1, z)));
        }
        uint16_t *s = score + (size_t)b * 32;
        _mm_storeu_si128((__m128i *)(s + 0), _mm256_castsi256_si128(a0));
        _mm_storeu_si128((__m128i *)(s + 8), _mm256_castsi256_si128(a1));
        _mm_storeu_si128((__m128i *)(s + 16), _mm256_extracti128_si256(a0, 1));
        _mm_storeu_si128((__m128i *)(s + 24), _mm256_extracti128_si256(a1, 1));
    }
}

// The k tokens with the largest scores (ties at the threshold broken by token id). Returns k.
int pqhead_topk(const uint16_t *score, int V, int k, int32_t *idx) {
    static __thread uint32_t hist[65536];
    memset(hist, 0, sizeof(hist));
    for (int v = 0; v < V; v++) hist[score[v]]++;
    int t = 65535, above = 0;
    while (t > 0 && above + (int)hist[t] < k) { above += hist[t]; t--; }
    int n = 0, need = k - above;       // every score > t, and `need` of the scores == t
    for (int v = 0; v < V && n < k; v++) {
        uint16_t s = score[v];
        if (s > t) idx[n++] = v;
        else if (s == t && need > 0) { idx[n++] = v; need--; }
    }
    return n;
}

// Exact logits for the shortlist from the bf16 output matrix W [V][d].
void pqhead_rescore(const float *h, int d, const uint16_t *W, const int32_t *idx, int k, float *logit) {
    for (int i = 0; i < k; i++) {
        const uint16_t *wr = W + (size_t)idx[i] * d;
        float a = 0.f;
        #pragma omp simd reduction(+:a)
        for (int j = 0; j < d; j++) {
            uint32_t u = (uint32_t)wr[j] << 16; float wf; memcpy(&wf, &u, 4);
            a += wf * h[j];
        }
        logit[i] = a;
    }
}

int pqhead_fwd(const float *h, int V, int d, int C, int L, const float *P, const float *scale,
               const uint8_t *codes, const uint16_t *W, int k, int32_t *idx, float *logit,
               uint16_t *score, uint8_t *lut8) {
    pqhead_lut(h, C, L, P, scale, lut8);
    pqhead_scan(codes, (V + 31) / 32, C, lut8, score);
    int n = pqhead_topk(score, V, k, idx);
    pqhead_rescore(h, d, W, idx, n, logit);
    return n;
}

void set_threads2(int t) { omp_set_num_threads(t); }

// ---------------------------------------------------------------- whole-pass drivers
// Run a list of projections back to back inside C, so that a benchmark can separate kernel time
// from the per-call cost of the Python wrappers. kernels.c is compiled into the same library.
void lut_fwd(const float *x, int N, int C, int K, int L, int m, const float *P, const float *Pn, const int8_t *Tq,
             const float *s, const float *r, const float *bias, float *y, int32_t *codes);
void bf16_fwd(const float *x, int N, int d, int m, const uint16_t *W, float *y);
void qk_fwd(const float *x, int N, int d, int m, int bits, int g, const uint8_t *Q, const uint16_t *S, const uint16_t *Z, float *y);

typedef struct {
    const float *x; float *y; int32_t *codes;
    const float *Pt, *Pn; const int8_t *Tq; const int32_t *ord, *sh; const float *scale, *bias;
    int N, C, K, L, m, encode, pf;
} lut2_job;
typedef struct {
    const float *x; float *y; int32_t *codes;
    const float *P, *Pn; const int8_t *Tq; const float *s, *r, *bias;
    int N, C, K, L, m;
} lut_job;
typedef struct {
    const float *x; float *y; int32_t *codes;
    const float *Pt, *Pn; const int8_t *Tq; const float *s, *r, *bias;
    int N, C, K, L, m, encode, pf;
} lut2f_job;
void lut2f_many(const lut2f_job *j, int n) {
    for (int i = 0; i < n; i++)
        lut2f_fwd(j[i].x, j[i].N, j[i].C, j[i].K, j[i].L, j[i].m, j[i].Pt, j[i].Pn, j[i].Tq, j[i].s, j[i].r, j[i].bias,
                  j[i].y, j[i].codes, j[i].encode, j[i].pf);
}
typedef struct { const float *x; float *y; const uint16_t *W; int N, d, m; } bf16_job;
typedef struct { const float *x; float *y; const uint8_t *Q; const uint16_t *S, *Z; int N, d, m, bits, g; } qk_job;

void lut2_many(const lut2_job *j, int n) {
    for (int i = 0; i < n; i++)
        lut2_fwd(j[i].x, j[i].N, j[i].C, j[i].K, j[i].L, j[i].m, j[i].Pt, j[i].Pn, j[i].Tq, j[i].ord, j[i].sh,
                 j[i].scale, j[i].bias, j[i].y, j[i].codes, j[i].encode, j[i].pf);
}
void lut_many(const lut_job *j, int n) {
    for (int i = 0; i < n; i++)
        lut_fwd(j[i].x, j[i].N, j[i].C, j[i].K, j[i].L, j[i].m, j[i].P, j[i].Pn, j[i].Tq, j[i].s, j[i].r, j[i].bias,
                j[i].y, j[i].codes);
}
void bf16_many(const bf16_job *j, int n) {
    for (int i = 0; i < n; i++) bf16_fwd(j[i].x, j[i].N, j[i].d, j[i].m, j[i].W, j[i].y);
}
void qk_many(const qk_job *j, int n) {
    for (int i = 0; i < n; i++) qk_fwd(j[i].x, j[i].N, j[i].d, j[i].m, j[i].bits, j[i].g, j[i].Q, j[i].S, j[i].Z, j[i].y);
}
