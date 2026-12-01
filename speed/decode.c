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
    if (p->kind == 0) { mm_bf16(x, N, p->d, p->m, p->W, y); return; }
    int32_t *codes = p->codes;
    int enc = !p->share;
    if (p->kind == 1)
        lut2_fwd(x, N, p->C, p->K, p->L, p->m, p->Pt, p->Pn, p->Tq, p->ord, p->sh, p->scale, p->bias, y, codes, enc, p->pf);
    else
        lut2f_fwd(x, N, p->C, p->K, p->L, p->m, p->Pt, p->Pn, p->Tq, p->s, p->r, p->bias, y, codes, enc, p->pf);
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

static void layer_fwd(model_t *M, int li, int N, int pos0) {
    layer_t *Ly = &M->layers[li];
    int d = M->d, hd = M->hd, nh = M->nh, nkv = M->nkv, ff = M->ff;
    for (int n = 0; n < N; n++) rmsnorm(M->x + (size_t)n * d, Ly->in_ln, M->xn + (size_t)n * d, d, M->eps);
    proj(&Ly->p[0], M->xn, N, M->q);
    proj(&Ly->p[1], M->xn, N, M->k);
    proj(&Ly->p[2], M->xn, N, M->v);
    qk_rope(M->q, N, nh, hd, Ly->q_norm, M->eps, M->cosb, M->sinb, pos0);
    qk_rope(M->k, N, nkv, hd, Ly->k_norm, M->eps, M->cosb, M->sinb, pos0);
    size_t lay = (size_t)li * nkv * M->maxlen * hd;
    for (int n = 0; n < N; n++)
        for (int g = 0; g < nkv; g++) {
            size_t at = lay + ((size_t)g * M->maxlen + pos0 + n) * hd;
            memcpy(M->kc + at, M->k + ((size_t)n * nkv + g) * hd, hd * 4);
            memcpy(M->vc + at, M->v + ((size_t)n * nkv + g) * hd, hd * 4);
        }
    float scl = 1.0f / sqrtf((float)hd);
    int grp = nh / nkv;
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
    proj(&Ly->p[3], M->att, N, M->o);
    for (size_t i = 0; i < (size_t)N * d; i++) M->x[i] += M->o[i];
    for (int n = 0; n < N; n++) rmsnorm(M->x + (size_t)n * d, Ly->post_ln, M->xn + (size_t)n * d, d, M->eps);
    proj(&Ly->p[4], M->xn, N, M->g);
    proj(&Ly->p[5], M->xn, N, M->u);
    for (size_t i = 0; i < (size_t)N * ff; i++) { float a = M->g[i]; M->g[i] = a / (1.0f + expf(-a)) * M->u[i]; }
    proj(&Ly->p[6], M->g, N, M->o);
    for (size_t i = 0; i < (size_t)N * d; i++) M->x[i] += M->o[i];
}

// Run tok[0..N) at positions len..len+N-1 and append them to the cache.
// Dense head: logits [N or 1][V] (all = 1: every token, else the last only); returns V.
// pq head: shortlist of the last token, idx[k] and logits[k]; returns its length.
int dec_forward(model_t *M, const int32_t *tok, int N, int all, float *logits, int32_t *idx) {
    if (M->len + N > M->maxlen) return -1;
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
        if (M->pq) {
            ret = pqhead_fwd(M->xn + (size_t)(nr - 1) * d, M->V, d, M->pq_C, M->pq_L, M->pq_P, M->pq_scale,
                             M->pq_codes, M->head, M->pq_k, idx, logits, M->score, M->lut8);
        } else {
            float *out = logits + (all ? (size_t)c0 * M->V : 0);
            mm_bf16(M->xn, nr, d, M->V, M->head, out);
        }
    }
    return ret;
}
