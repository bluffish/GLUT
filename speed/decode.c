// Fused Qwen3 decode step: one C call runs N new tokens through the whole model (embedding, every
// decoder layer with its KV cache, final norm, output head), so a draft or verify step costs one
// call from Python instead of a PyTorch forward with ~200 projection calls.
//
// Projections use mm_bf16 below (dense bf16) and the kernels of kernels2.c: lut2_fwd (lookup
// tables, power-of-two steps, integer accumulation) and lut2f_fwd (lookup tables, any steps).
// Everything else (RMSNorm, q/k head norms, RoPE, attention, SiLU, residuals) is fp32 here.
// Output head: dense bf16 over the whole vocabulary, or the product-quantized head (pqhead_fwd),
// which returns a shortlist of token ids and their exact logits.
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>
#include <float.h>
#include <omp.h>

#define NMAX 16          // tokens per kernel call; longer inputs are processed in chunks
#define TMAX 8192        // longest sequence the attention scratch supports

void bf16_fwd(const float *x, int N, int d, int m, const uint16_t *W, float *y);
void lut2_fwd(const float *x, int N, int C, int K, int L, int m, const float *Pt, const float *Pn, const int8_t *Tq,
              const int32_t *ord, const int32_t *sh, const float *scale, const float *bias,
              float *y, int32_t *codes, int encode, int pf);
void lut2f_fwd(const float *x, int N, int C, int K, int L, int m, const float *Pt, const float *Pn, const int8_t *Tq,
               const float *s, const float *r, const float *bias, float *y, int32_t *codes, int encode, int pf);
int pqhead_fwd(const float *h, int V, int d, int C, int L, const float *P, const float *scale,
               const uint8_t *codes, const uint16_t *W, int k, int32_t *idx, float *logit,
               uint16_t *score, uint8_t *lut8);

// Dense bf16 projection y[n] = W x[n] for a few tokens at once (the verify step). bf16_fwd converts
// each weight once per token, so its cost grows with N; this converts a block of RB rows once and
// applies it to up to TB tokens held in registers, so the weights are read and converted once per call.
#ifdef __AVX512F__
#include <immintrin.h>
#define RB 4
#define TB 6
static inline __m512 ldbf(const uint16_t *p) {
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)p)), 16));
}
static inline __attribute__((always_inline)) void mm_blk(const float *x, int d, int m, const uint16_t *const *wr,
                                                         int R, int j0, float *y, const int nt) {
    __m512 acc[RB][TB];
    for (int r = 0; r < RB; r++)
        for (int t = 0; t < nt; t++) acc[r][t] = _mm512_setzero_ps();
    for (int i = 0; i < d; i += 16) {
        __m512 w[RB];
        for (int r = 0; r < RB; r++) w[r] = ldbf(wr[r] + i);
        for (int t = 0; t < nt; t++) {
            __m512 xv = _mm512_loadu_ps(x + (size_t)t * d + i);
            for (int r = 0; r < RB; r++) acc[r][t] = _mm512_fmadd_ps(w[r], xv, acc[r][t]);
        }
    }
    for (int t = 0; t < nt; t++)
        for (int r = 0; r < R; r++) y[(size_t)t * m + j0 + r] = _mm512_reduce_add_ps(acc[r][t]);
}
static void mm_bf16(const float *x, int N, int d, int m, const uint16_t *W, float *y) {
    if (d % 16) { bf16_fwd(x, N, d, m, W, y); return; }
    int nb = (m + RB - 1) / RB;
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < nb; b++) {
        int j0 = b * RB, R = m - j0 < RB ? m - j0 : RB;
        const uint16_t *wr[RB];
        for (int r = 0; r < RB; r++) wr[r] = W + (size_t)(j0 + (r < R ? r : 0)) * d;
        for (int n0 = 0; n0 < N; n0 += TB) {
            const float *xn = x + (size_t)n0 * d; float *yn = y + (size_t)n0 * m;
            switch (N - n0 < TB ? N - n0 : TB) {
                case 1: mm_blk(xn, d, m, wr, R, j0, yn, 1); break;
                case 2: mm_blk(xn, d, m, wr, R, j0, yn, 2); break;
                case 3: mm_blk(xn, d, m, wr, R, j0, yn, 3); break;
                case 4: mm_blk(xn, d, m, wr, R, j0, yn, 4); break;
                case 5: mm_blk(xn, d, m, wr, R, j0, yn, 5); break;
                default: mm_blk(xn, d, m, wr, R, j0, yn, 6); break;
            }
        }
    }
}
#else
#define mm_bf16 bf16_fwd
#endif

typedef struct {
    int kind;            // 0 bf16, 1 lut2 (pow2 integer tables), 2 lut2f (float steps)
    int d, m;
    int C, K, L;
    int share;           // 1: reuse the codes of the previous projection (same input, same prototypes)
    int pf;
    const uint16_t *W;   // bf16 [m][d]
    const float *Pt, *Pn;
    const int8_t *Tq;
    const int32_t *ord, *sh;
    const float *scale;  // lut2
    const float *s, *r;  // lut2f
    const float *bias;
    int32_t *codes;      // [NMAX][C], set by dec_init
    const int8_t *Tb;    // lut2 tables in 64-column blocks [m/64][C][K][64], chunks in ord order (NULL: use Tq)
} proj_t;

typedef struct {
    const float *in_ln, *post_ln, *q_norm, *k_norm;   // fp32
    proj_t p[7];         // q, k, v, o, gate, up, down
} layer_t;

typedef struct {
    int nl, d, nh, nkv, hd, ff, V, maxlen;
    float eps, theta;
    const uint16_t *emb;     // bf16 [V][d]
    const float *norm;       // final RMSNorm weight
    const uint16_t *head;    // bf16 [V][d]
    int pq, pq_C, pq_L, pq_k;
    const float *pq_P, *pq_scale;
    const uint8_t *pq_codes;
    layer_t *layers;
    // state, allocated by dec_init
    int len;
    float *kc, *vc;          // [nl][nkv][maxlen][hd]
    float *cosb, *sinb;      // [maxlen][hd/2]
    float *x, *xn, *q, *k, *v, *att, *o, *g, *u;
    uint16_t *score; uint8_t *lut8;
} model_t;

// Wall time per stage, summed over calls (dec_prof / dec_prof_reset): 0 lookup projections, 1 bf16 projections,
// 2 attention, 3 norms, RoPE, KV copy, residuals and SiLU, 4 output head, 5 whole dec_forward, 6 calls.
static double g_prof[8];
#define TIC double t_ = omp_get_wtime()
#define TOC(i) g_prof[i] += omp_get_wtime() - t_
void dec_prof(double *out) { memcpy(out, g_prof, sizeof g_prof); }
void dec_prof_reset(void) { memset(g_prof, 0, sizeof g_prof); }
// Cost of one empty parallel region (fork + join) with the current thread count, in seconds.
double dec_omp_overhead(int reps) {
    volatile int sink = 0;
    double t = omp_get_wtime();
    for (int r = 0; r < reps; r++) {
        #pragma omp parallel
        { if (omp_get_thread_num() == 0) sink++; }
    }
    return (omp_get_wtime() - t) / reps;
}

static void *al(size_t n) { void *p = aligned_alloc(64, (n + 63) / 64 * 64); memset(p, 0, (n + 63) / 64 * 64); return p; }

int dec_init(model_t *M) {
    int N = NMAX;
    if (M->maxlen > TMAX) return -1;
    size_t kv = (size_t)M->nl * M->nkv * M->maxlen * M->hd;
    M->kc = al(kv * 4); M->vc = al(kv * 4);
    int h2 = M->hd / 2;
    M->cosb = al((size_t)M->maxlen * h2 * 4); M->sinb = al((size_t)M->maxlen * h2 * 4);
    for (int i = 0; i < h2; i++) {
        float inv = 1.0f / powf(M->theta, (float)(2 * i) / (float)M->hd);    // as transformers, in fp32
        for (int p = 0; p < M->maxlen; p++) {
            float f = (float)p * inv;
            M->cosb[(size_t)p * h2 + i] = cosf(f);
            M->sinb[(size_t)p * h2 + i] = sinf(f);
        }
    }
    int qd = M->nh * M->hd, kd = M->nkv * M->hd;
    M->x = al((size_t)N * M->d * 4); M->xn = al((size_t)N * M->d * 4); M->o = al((size_t)N * M->d * 4);
    M->q = al((size_t)N * qd * 4); M->att = al((size_t)N * qd * 4);
    M->k = al((size_t)N * kd * 4); M->v = al((size_t)N * kd * 4);
    M->g = al((size_t)N * M->ff * 4); M->u = al((size_t)N * M->ff * 4);
    for (int l = 0; l < M->nl; l++)
        for (int j = 0; j < 7; j++) {
            proj_t *p = &M->layers[l].p[j];
            // a projection that reuses codes points at the buffer of the one that computed them
            p->codes = !p->kind ? NULL : (p->share && j > 0) ? M->layers[l].p[j - 1].codes : al((size_t)N * p->C * 4);
        }
    M->score = al((size_t)(M->V + 31) / 32 * 32 * 2);
    M->lut8 = al((size_t)(M->pq ? M->pq_C : 1) * 16);
    M->len = 0;
    return 0;
}

void dec_free(model_t *M) {
    free(M->kc); free(M->vc); free(M->cosb); free(M->sinb);
    free(M->x); free(M->xn); free(M->o); free(M->q); free(M->att); free(M->k); free(M->v); free(M->g); free(M->u);
    for (int l = 0; l < M->nl; l++)
        for (int j = 0; j < 7; j++) if (!M->layers[l].p[j].share) free(M->layers[l].p[j].codes);
    free(M->score); free(M->lut8);
}

void dec_set_len(model_t *M, int len) { M->len = len; }
int dec_get_len(const model_t *M) { return M->len; }

static void rmsnorm(const float *x, const float *w, float *y, int n, float eps) {
    float ss = 0.f;
    #pragma omp simd reduction(+:ss)
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float r = 1.0f / sqrtf(ss / n + eps);
    #pragma omp simd
    for (int i = 0; i < n; i++) y[i] = x[i] * r * w[i];
}

static void proj(const proj_t *p, const float *x, int N, float *y) {
    TIC;
    if (p->kind == 0) { mm_bf16(x, N, p->d, p->m, p->W, y); TOC(1); return; }
    int32_t *codes = p->codes;
    int enc = !p->share;
    if (p->kind == 1)
        lut2_fwd(x, N, p->C, p->K, p->L, p->m, p->Pt, p->Pn, p->Tq, p->ord, p->sh, p->scale, p->bias, y, codes, enc, p->pf);
    else
        lut2f_fwd(x, N, p->C, p->K, p->L, p->m, p->Pt, p->Pn, p->Tq, p->s, p->r, p->bias, y, codes, enc, p->pf);
    TOC(0);
}

// q/k head norm, then RoPE (rotate_half form), for N tokens starting at position pos0
static void qk_rope(float *t, int N, int nh, int hd, const float *w, float eps, const float *cb, const float *sb, int pos0) {
    int h2 = hd / 2;
    for (int n = 0; n < N; n++) {
        const float *c = cb + (size_t)(pos0 + n) * h2, *s = sb + (size_t)(pos0 + n) * h2;
        for (int h = 0; h < nh; h++) {
            float *a = t + ((size_t)n * nh + h) * hd;
            rmsnorm(a, w, a, hd, eps);
            for (int i = 0; i < h2; i++) {
                float x1 = a[i], x2 = a[i + h2];
                a[i] = x1 * c[i] - x2 * s[i];
                a[i + h2] = x2 * c[i] + x1 * s[i];
            }
        }
    }
}


// ---- Lookup projections split by output columns (kind 1 with Tb) ----
// A work item is one block of 64 output columns: for every input chunk (in ord order, so equal shifts are
// adjacent) it reads the one 64-byte line its code selects, sums in int16 per shift group, and writes the
// finished columns, so no thread-partial sums and no serial merge. All projections that read the same input
// run in one parallel region: encode (each distinct encoder once), one barrier, then all their blocks.
#define CB 64
#define LPF 16           // prefetch distance in chunks
#ifdef __AVX512BW__
static inline void blk_sum(const proj_t *p, int b, const int32_t *cd, __m512i a32[4]) {
    const int C = p->C, K = p->K;
    const int8_t *T = p->Tb + (size_t)b * C * K * CB;
    const int32_t *ord = p->ord, *sh = p->sh;
    __m512i h0 = _mm512_setzero_si512(), h1 = _mm512_setzero_si512();
    for (int q = 0; q < 4; q++) a32[q] = _mm512_setzero_si512();
    int s = sh[ord[0]], cnt = 0;
    for (int i = 0; i < C; i++) {
        int si = sh[ord[i]];
        if (si != s || cnt == 255) {
            __m128i sc = _mm_cvtsi32_si128(s);
            a32[0] = _mm512_add_epi32(a32[0], _mm512_sll_epi32(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(h0)), sc));
            a32[1] = _mm512_add_epi32(a32[1], _mm512_sll_epi32(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(h0, 1)), sc));
            a32[2] = _mm512_add_epi32(a32[2], _mm512_sll_epi32(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(h1)), sc));
            a32[3] = _mm512_add_epi32(a32[3], _mm512_sll_epi32(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(h1, 1)), sc));
            h0 = h1 = _mm512_setzero_si512(); s = si; cnt = 0;
        }
        if (i + LPF < C) _mm_prefetch((const char *)(T + ((size_t)(i + LPF) * K + cd[ord[i + LPF]]) * CB), _MM_HINT_T0);
        __m512i r = _mm512_load_si512((const void *)(T + ((size_t)i * K + cd[ord[i]]) * CB));
        h0 = _mm512_add_epi16(h0, _mm512_cvtepi8_epi16(_mm512_castsi512_si256(r)));
        h1 = _mm512_add_epi16(h1, _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(r, 1)));
        cnt++;
    }
    __m128i sc = _mm_cvtsi32_si128(s);
    a32[0] = _mm512_add_epi32(a32[0], _mm512_sll_epi32(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(h0)), sc));
    a32[1] = _mm512_add_epi32(a32[1], _mm512_sll_epi32(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(h0, 1)), sc));
    a32[2] = _mm512_add_epi32(a32[2], _mm512_sll_epi32(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(h1)), sc));
    a32[3] = _mm512_add_epi32(a32[3], _mm512_sll_epi32(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(h1, 1)), sc));
}
// 64 finished outputs of block b: v = a32 * scale + bias
static inline void blk_out(const proj_t *p, int b, const __m512i a32[4], float *v) {
    for (int q = 0; q < 4; q++) {
        int j = b * CB + q * 16;
        __m512 f = _mm512_mul_ps(_mm512_cvtepi32_ps(a32[q]), _mm512_loadu_ps(p->scale + j));
        if (p->bias) f = _mm512_add_ps(f, _mm512_loadu_ps(p->bias + j));
        _mm512_storeu_ps(v + q * 16, f);
    }
}
static int lut_ok(const proj_t *p) { return p->kind == 1 && p->Tb && p->m % CB == 0; }
#else
static int lut_ok(const proj_t *p) { (void)p; return 0; }
#endif

static void encode(const proj_t *p, const float *x, int N) {
    const int C = p->C, K = p->K, L = p->L;
    #pragma omp for schedule(static) nowait
    for (int c = 0; c < C; c++)
        for (int n = 0; n < N; n++) {
            const float *xc = x + (size_t)n * C * L + (size_t)c * L, *pt = p->Pt + (size_t)c * L * K;
            float dd[64];
            for (int k = 0; k < K; k++) dd[k] = p->Pn[(size_t)c * K + k];
            for (int l = 0; l < L; l++) {
                float xl = xc[l];
                #pragma omp simd
                for (int k = 0; k < K; k++) dd[k] += xl * pt[l * K + k];
            }
            int bk = 0; float best = dd[0];
            for (int k = 1; k < K; k++) if (dd[k] < best) { best = dd[k]; bk = k; }
            p->codes[(size_t)n * C + c] = bk;
        }
}

// mode 0: y[j] = W x for each projection (np of them, outputs ys[j], row stride m_j)
// mode 1 (gate/up, np = 2): ys[0] = silu(gate) * up
// mode 2 (np = 1): ys[0] += W x   (residual)
static void lut_group(const proj_t *const *ps, int np, const float *x, int N, float *const *ys, int mode) {
#ifdef __AVX512BW__
    int off[8], nbt = 0;
    for (int j = 0; j < np; j++) { off[j] = nbt; nbt += ps[j]->m / CB; }
    if (mode == 1) nbt = ps[0]->m / CB;
    #pragma omp parallel
    {
        for (int j = 0; j < np; j++) if (!ps[j]->share) encode(ps[j], x, N);
        #pragma omp barrier
        #pragma omp for schedule(static)
        for (int bi = 0; bi < nbt; bi++) {
            int j = 0;
            while (mode != 1 && j + 1 < np && bi >= off[j + 1]) j++;
            const proj_t *p = ps[j];
            int b = bi - off[j], m = p->m;
            for (int n = 0; n < N; n++) {
                __m512i a[4]; float v[CB] __attribute__((aligned(64)));
                blk_sum(p, b, p->codes + (size_t)n * p->C, a);
                blk_out(p, b, a, v);
                float *y = ys[j] + (size_t)n * m + (size_t)b * CB;
                if (mode == 0) memcpy(y, v, sizeof v);
                else if (mode == 2) for (int i = 0; i < CB; i++) y[i] += v[i];
                else {
                    __m512i a2[4]; float u[CB] __attribute__((aligned(64)));
                    blk_sum(ps[1], b, ps[1]->codes + (size_t)n * ps[1]->C, a2);
                    blk_out(ps[1], b, a2, u);
                    for (int i = 0; i < CB; i++) y[i] = v[i] / (1.0f + expf(-v[i])) * u[i];
                }
            }
        }
    }
#else
    (void)ps; (void)np; (void)x; (void)N; (void)ys; (void)mode;
#endif
}

static void layer_fwd(model_t *M, int li, int N, int pos0) {
    layer_t *Ly = &M->layers[li];
    int d = M->d, hd = M->hd, nh = M->nh, nkv = M->nkv, ff = M->ff;
    { TIC; for (int n = 0; n < N; n++) rmsnorm(M->x + (size_t)n * d, Ly->in_ln, M->xn + (size_t)n * d, d, M->eps); TOC(3); }
    const proj_t *P = Ly->p;
    int fast = lut_ok(&P[0]) && lut_ok(&P[1]) && lut_ok(&P[2]) && lut_ok(&P[3]) && lut_ok(&P[4]) && lut_ok(&P[5]) && lut_ok(&P[6]);
    if (fast) {
        TIC;
        const proj_t *g[3] = {&P[0], &P[1], &P[2]}; float *y[3] = {M->q, M->k, M->v};
        lut_group(g, 3, M->xn, N, y, 0);
        TOC(0);
    } else {
        proj(&Ly->p[0], M->xn, N, M->q);
        proj(&Ly->p[1], M->xn, N, M->k);
        proj(&Ly->p[2], M->xn, N, M->v);
    }
    TIC;
    qk_rope(M->q, N, nh, hd, Ly->q_norm, M->eps, M->cosb, M->sinb, pos0);
    qk_rope(M->k, N, nkv, hd, Ly->k_norm, M->eps, M->cosb, M->sinb, pos0);
    size_t lay = (size_t)li * nkv * M->maxlen * hd;
    for (int n = 0; n < N; n++)
        for (int g = 0; g < nkv; g++) {
            size_t at = lay + ((size_t)g * M->maxlen + pos0 + n) * hd;
            memcpy(M->kc + at, M->k + ((size_t)n * nkv + g) * hd, hd * 4);
            memcpy(M->vc + at, M->v + ((size_t)n * nkv + g) * hd, hd * 4);
        }
    TOC(3);
    float scl = 1.0f / sqrtf((float)hd);
    int grp = nh / nkv;
    t_ = omp_get_wtime();
    #pragma omp parallel for collapse(2) schedule(static)
    for (int n = 0; n < N; n++)
        for (int h = 0; h < nh; h++) {
            int T = pos0 + n + 1, g = h / grp;
            const float *qv = M->q + ((size_t)n * nh + h) * hd;
            const float *K = M->kc + lay + (size_t)g * M->maxlen * hd, *V = M->vc + lay + (size_t)g * M->maxlen * hd;
            float sc[TMAX], mx = -FLT_MAX;
            for (int t = 0; t < T; t++) {
                const float *kt = K + (size_t)t * hd;
                float a = 0.f;
                #pragma omp simd reduction(+:a)
                for (int i = 0; i < hd; i++) a += qv[i] * kt[i];
                a *= scl; sc[t] = a; if (a > mx) mx = a;
            }
            float den = 0.f;
            for (int t = 0; t < T; t++) { sc[t] = expf(sc[t] - mx); den += sc[t]; }
            float *out = M->att + ((size_t)n * nh + h) * hd;
            float acc[512];
            for (int i = 0; i < hd; i++) acc[i] = 0.f;
            for (int t = 0; t < T; t++) {
                const float *vt = V + (size_t)t * hd; float w = sc[t];
                #pragma omp simd
                for (int i = 0; i < hd; i++) acc[i] += w * vt[i];
            }
            float id = 1.0f / den;
            for (int i = 0; i < hd; i++) out[i] = acc[i] * id;
        }
    TOC(2);
    if (fast) {
        { TIC; const proj_t *g[1] = {&P[3]}; float *y[1] = {M->x}; lut_group(g, 1, M->att, N, y, 2); TOC(0); }
        { TIC; for (int n = 0; n < N; n++) rmsnorm(M->x + (size_t)n * d, Ly->post_ln, M->xn + (size_t)n * d, d, M->eps); TOC(3); }
        { TIC; const proj_t *g[2] = {&P[4], &P[5]}; float *y[1] = {M->g}; lut_group(g, 2, M->xn, N, y, 1); TOC(0); }
        { TIC; const proj_t *g[1] = {&P[6]}; float *y[1] = {M->x}; lut_group(g, 1, M->g, N, y, 2); TOC(0); }
        return;
    }
    proj(&Ly->p[3], M->att, N, M->o);
    t_ = omp_get_wtime();
    for (size_t i = 0; i < (size_t)N * d; i++) M->x[i] += M->o[i];
    for (int n = 0; n < N; n++) rmsnorm(M->x + (size_t)n * d, Ly->post_ln, M->xn + (size_t)n * d, d, M->eps);
    TOC(3);
    proj(&Ly->p[4], M->xn, N, M->g);
    proj(&Ly->p[5], M->xn, N, M->u);
    t_ = omp_get_wtime();
    for (size_t i = 0; i < (size_t)N * ff; i++) { float a = M->g[i]; M->g[i] = a / (1.0f + expf(-a)) * M->u[i]; }
    TOC(3);
    proj(&Ly->p[6], M->g, N, M->o);
    t_ = omp_get_wtime();
    for (size_t i = 0; i < (size_t)N * d; i++) M->x[i] += M->o[i];
    TOC(3);
}

// Run tok[0..N) at positions len..len+N-1 and append them to the cache.
// Dense head: logits [N or 1][V] (all = 1: every token, else the last only); returns V.
// pq head: shortlist of the last token, idx[k] and logits[k]; returns its length.
int dec_forward(model_t *M, const int32_t *tok, int N, int all, float *logits, int32_t *idx) {
    if (M->len + N > M->maxlen) return -1;
    double t0 = omp_get_wtime();
    int d = M->d, ret = M->V;
    for (int c0 = 0; c0 < N; c0 += NMAX) {
        int n = N - c0 < NMAX ? N - c0 : NMAX, pos0 = M->len;
        for (int i = 0; i < n; i++) {
            const uint16_t *e = M->emb + (size_t)tok[c0 + i] * d;
            float *x = M->x + (size_t)i * d;
            for (int j = 0; j < d; j++) { uint32_t w = (uint32_t)e[j] << 16; memcpy(x + j, &w, 4); }
        }
        for (int l = 0; l < M->nl; l++) layer_fwd(M, l, n, pos0);
        M->len += n;
        int last = c0 + n == N;
        if (!all && !last) continue;
        int r0 = all ? 0 : n - 1, nr = all ? n : 1;
        for (int i = r0; i < n; i++) rmsnorm(M->x + (size_t)i * d, M->norm, M->xn + (size_t)(i - r0) * d, d, M->eps);
        TIC;
        if (M->pq) {
            ret = pqhead_fwd(M->xn + (size_t)(nr - 1) * d, M->V, d, M->pq_C, M->pq_L, M->pq_P, M->pq_scale,
                             M->pq_codes, M->head, M->pq_k, idx, logits, M->score, M->lut8);
        } else {
            float *out = logits + (all ? (size_t)c0 * M->V : 0);
            mm_bf16(M->xn, nr, d, M->V, M->head, out);
        }
        TOC(4);
    }
    g_prof[5] += omp_get_wtime() - t0; g_prof[6] += 1;
    return ret;
}
