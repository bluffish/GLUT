// A whole Qwen3 decoder forward and the speculative-sampling loop in C, on top of the projection
// kernels in kernels.c and kernels2.c. Nothing here goes through PyTorch: one call generates all
// the tokens of a prompt. The target-alone baseline (dec_ar) runs on the same code.
//
// Layout of a model: Model -> Layer[n_layers] -> 7 Proj per layer. A Proj is one linear map in any of
// the formats the kernels support (bf16, k-bit groups, lookup tables on either lookup kernel).
// Activations are float32. Build: speed/build.sh (libdec.so).
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>

#define CH 8            // tokens per forward chunk (the kernels take small batches)
#define MAXT 4096       // longest sequence a State can hold

void lut_fwd(const float *x, int N, int C, int K, int L, int m, const float *P, const float *Pn, const int8_t *Tq,
             const float *s, const float *r, const float *bias, float *y, int32_t *codes);
void bf16_fwd(const float *x, int N, int d, int m, const uint16_t *W, float *y);
void qk_fwd(const float *x, int N, int d, int m, int bits, int g, const uint8_t *Q, const uint16_t *S, const uint16_t *Z, float *y);
void lut2_fwd(const float *x, int N, int C, int K, int L, int m, const float *Pt, const float *Pn, const int8_t *Tq,
              const int32_t *ord, const int32_t *sh, const float *scale, const float *bias,
              float *y, int32_t *codes, int encode, int pf);
void lut2f_fwd(const float *x, int N, int C, int K, int L, int m, const float *Pt, const float *Pn, const int8_t *Tq,
               const float *s, const float *r, const float *bias, float *y, int32_t *codes, int encode, int pf);
int pqhead_fwd(const float *h, int V, int d, int C, int L, const float *P, const float *scale,
               const uint8_t *codes, const uint16_t *W, int k, int32_t *idx, float *logit,
               uint16_t *score, uint8_t *lut8);

enum { P_BF16 = 0, P_QK = 1, P_LUT = 2, P_LUT2F = 3, P_LUT2I = 4, P_ZERO = 5 };
enum { H_BF16 = 0, H_PQ = 1 };

typedef struct {
    int32_t kind, d, m, bits, g, C, K, L, encode, pf;
    const void *a0, *a1, *a2, *a3, *a4, *a5, *a6;      // per kind, see proj()
} Proj;

typedef struct {
    const float *n1, *n2, *qn, *kn;                    // RMSNorm weights: block input, MLP input, q heads, k heads
    Proj q, k, v, o, gate, up, down;
} Layer;

typedef struct {
    int32_t n_layers, d, n_heads, n_kv, hd, inter, V, max_T;
    float eps, theta;
    const uint16_t *embed;                              // bf16 [V, d]
    const float *norm;                                  // final RMSNorm weight
    const Layer *layers;
    int32_t head_kind, hC, hL, hk;
    const uint16_t *Wh;                                 // bf16 [V, d] output matrix
    const float *hP, *hscale;                           // lookup head: prototypes [hC][16][hL], input scale [d] or NULL
    const uint8_t *hcodes;                              // lookup head: packed 4-bit codes
} Model;

typedef struct {
    int T;                                              // tokens in the cache
    float *Kc, *Vc;                                     // [n_layers][n_kv][max_T][hd]
    float *cos, *sin;                                   // [max_T][hd/2]
    float *h, *xn, *q, *k, *v, *att, *o, *gate, *up, *mlp;
    int32_t *codes;
    uint16_t *score; uint8_t *lut8;                     // lookup-head scratch
} State;

static inline float bf2f(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f; }

// exp without libm so that loops over it vectorize (Cephes expf polynomial, about 1e-7 relative)
static inline float fexp(float x) {
    x = x < -87.f ? -87.f : (x > 88.f ? 88.f : x);
    float t = x * 1.44269504088896341f;
    int32_t ki = (int32_t)(t + (t < 0.f ? -0.5f : 0.5f));
    float kf = (float)ki;
    float r = x - kf * 0.693359375f;
    r -= kf * -2.12194440e-4f;
    float p = 1.9875691500e-4f;
    p = p * r + 1.3981999507e-3f;
    p = p * r + 8.3334519073e-3f;
    p = p * r + 4.1665795894e-2f;
    p = p * r + 1.6666665459e-1f;
    p = p * r + 5.0000001201e-1f;
    float y = p * r * r + r + 1.f;
    uint32_t b = (uint32_t)(ki + 127) << 23; float two; memcpy(&two, &b, 4);
    return y * two;
}

static void rms(const float *x, const float *w, float eps, int n, float *y) {
    float ss = 0.f;
    #pragma omp simd reduction(+:ss)
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float sc = 1.f / sqrtf(ss / (float)n + eps);
    #pragma omp simd
    for (int i = 0; i < n; i++) y[i] = x[i] * sc * w[i];
}

static void rope(float *x, int hd, const float *c, const float *s) {
    int h = hd / 2;
    #pragma omp simd
    for (int i = 0; i < h; i++) {
        float a = x[i], b = x[i + h];
        x[i] = a * c[i] - b * s[i];
        x[i + h] = b * c[i] + a * s[i];
    }
}

// bf16 projection of several tokens at once (verification). Each weight row is converted to float
// once, in blocks that stay in L1, and the tokens take their dot products from the same block four
// at a time, so the adds of different tokens do not wait on each other.
// DEC_BF16_MULTI: 0 = bf16_fwd (kernels.c) for every N, 1 = this kernel for N > 1, 2 (default) = this kernel for every N.
// For one token it is also faster than bf16_fwd, whose single running sum makes each add wait for the last.
// 3 = the register-blocked kernel from the fused decoder (speed/decode.c on master, mm_bf16): 4 weight rows
// x up to 6 tokens of accumulators held in registers, so each weight is loaded and converted once per call.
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
static int mm_blocked(const float *x, int N, int d, int m, const uint16_t *W, float *y) {
    if (d % 16) return 0;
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
    return 1;
}
#else
static int mm_blocked(const float *x, int N, int d, int m, const uint16_t *W, float *y) { return 0; }
#endif
static int g_multi = -1;
static void bf16_any(const float *x, int N, int d, int m, const uint16_t *W, float *y) {
    if (g_multi < 0) { const char *e = getenv("DEC_BF16_MULTI"); g_multi = e ? atoi(e) : 2; }
    if (g_multi == 3 && mm_blocked(x, N, d, m, W, y)) return;
    if (!g_multi || (N == 1 && g_multi < 2)) { bf16_fwd(x, N, d, m, W, y); return; }
    #pragma omp parallel for schedule(static)
    for (int j = 0; j < m; j++) {
        const uint16_t *wr = W + (size_t)j * d;
        float acc[CH] = {0}, wf[256];
        for (int i0 = 0; i0 < d; i0 += 256) {
            const int w = d - i0 < 256 ? d - i0 : 256;
            #pragma omp simd
            for (int i = 0; i < w; i++) wf[i] = bf2f(wr[i0 + i]);
            int n = 0;
            for (; n + 4 <= N; n += 4) {
                const float *x0 = x + (size_t)n * d + i0, *x1 = x0 + d, *x2 = x1 + d, *x3 = x2 + d;
                float t0 = 0.f, t1 = 0.f, t2 = 0.f, t3 = 0.f;
                #pragma omp simd reduction(+:t0,t1,t2,t3)
                for (int i = 0; i < w; i++) { const float wv = wf[i]; t0 += wv * x0[i]; t1 += wv * x1[i]; t2 += wv * x2[i]; t3 += wv * x3[i]; }
                acc[n] += t0; acc[n + 1] += t1; acc[n + 2] += t2; acc[n + 3] += t3;
            }
            for (; n + 3 <= N; n += 3) {
                const float *x0 = x + (size_t)n * d + i0, *x1 = x0 + d, *x2 = x1 + d;
                float t0 = 0.f, t1 = 0.f, t2 = 0.f;
                #pragma omp simd reduction(+:t0,t1,t2)
                for (int i = 0; i < w; i++) { const float wv = wf[i]; t0 += wv * x0[i]; t1 += wv * x1[i]; t2 += wv * x2[i]; }
                acc[n] += t0; acc[n + 1] += t1; acc[n + 2] += t2;
            }
            for (; n + 2 <= N; n += 2) {
                const float *x0 = x + (size_t)n * d + i0, *x1 = x0 + d;
                float t0 = 0.f, t1 = 0.f;
                #pragma omp simd reduction(+:t0,t1)
                for (int i = 0; i < w; i++) { const float wv = wf[i]; t0 += wv * x0[i]; t1 += wv * x1[i]; }
                acc[n] += t0; acc[n + 1] += t1;
            }
            if (n < N) {                                    // one token left: four partial sums over quarters of the block
                const float *x0 = x + (size_t)n * d + i0;
                const int q = w / 4;
                float t0 = 0.f, t1 = 0.f, t2 = 0.f, t3 = 0.f;
                #pragma omp simd reduction(+:t0,t1,t2,t3)
                for (int i = 0; i < q; i++) {
                    t0 += wf[i] * x0[i]; t1 += wf[i + q] * x0[i + q]; t2 += wf[i + 2 * q] * x0[i + 2 * q]; t3 += wf[i + 3 * q] * x0[i + 3 * q];
                }
                for (int i = 4 * q; i < w; i++) t0 += wf[i] * x0[i];
                acc[n] += t0 + t1 + t2 + t3;
            }
        }
        for (int n = 0; n < N; n++) y[(size_t)n * m + j] = acc[n];
    }
}

static void proj(const Proj *p, const float *x, int N, float *y, int32_t *codes) {
    switch (p->kind) {
    case P_BF16:
        bf16_any(x, N, p->d, p->m, p->a0, y);
        if (p->a6) { const float *b = p->a6; for (int n = 0; n < N; n++) for (int j = 0; j < p->m; j++) y[(size_t)n * p->m + j] += b[j]; }
        break;
    case P_QK: qk_fwd(x, N, p->d, p->m, p->bits, p->g, p->a0, p->a1, p->a2, y); break;
    case P_LUT: lut_fwd(x, N, p->C, p->K, p->L, p->m, p->a0, p->a1, p->a2, p->a3, p->a4, p->a6, y, codes); break;
    case P_LUT2F: lut2f_fwd(x, N, p->C, p->K, p->L, p->m, p->a0, p->a1, p->a2, p->a3, p->a4, p->a6, y, codes, p->encode, p->pf); break;
    case P_LUT2I: lut2_fwd(x, N, p->C, p->K, p->L, p->m, p->a0, p->a1, p->a2, p->a3, p->a4, p->a5, p->a6, y, codes, p->encode, p->pf); break;
    default: memset(y, 0, sizeof(float) * (size_t)N * p->m);
    }
}

State *dec_new_state(const Model *M) {
    State *S = calloc(1, sizeof(State));
    int hd = M->hd, d = M->d, qd = M->n_heads * hd, kd = M->n_kv * hd;
    size_t cache = (size_t)M->n_layers * M->n_kv * M->max_T * hd;
    S->Kc = malloc(sizeof(float) * cache); S->Vc = malloc(sizeof(float) * cache);
    S->cos = malloc(sizeof(float) * M->max_T * (hd / 2)); S->sin = malloc(sizeof(float) * M->max_T * (hd / 2));
    for (int t = 0; t < M->max_T; t++)
        for (int i = 0; i < hd / 2; i++) {
            double a = (double)t * pow((double)M->theta, -2.0 * i / hd);
            S->cos[(size_t)t * (hd / 2) + i] = (float)cos(a); S->sin[(size_t)t * (hd / 2) + i] = (float)sin(a);
        }
    int big = M->inter > qd ? M->inter : qd; if (d > big) big = d;
    S->h = malloc(sizeof(float) * CH * d); S->xn = malloc(sizeof(float) * CH * d); S->o = malloc(sizeof(float) * CH * d);
    S->mlp = malloc(sizeof(float) * CH * d);
    S->q = malloc(sizeof(float) * CH * qd); S->att = malloc(sizeof(float) * CH * qd);
    S->k = malloc(sizeof(float) * CH * kd); S->v = malloc(sizeof(float) * CH * kd);
    S->gate = malloc(sizeof(float) * CH * M->inter); S->up = malloc(sizeof(float) * CH * M->inter);
    S->codes = malloc(sizeof(int32_t) * CH * big);
    S->score = malloc(sizeof(uint16_t) * ((M->V + 31) / 32 * 32 + 64));
    S->lut8 = malloc((size_t)(M->hC > 0 ? M->hC : 1) * 16 + 64);
    return S;
}

void dec_free_state(State *S) {
    free(S->Kc); free(S->Vc); free(S->cos); free(S->sin); free(S->h); free(S->xn); free(S->o); free(S->mlp);
    free(S->q); free(S->att); free(S->k); free(S->v); free(S->gate); free(S->up); free(S->codes); free(S->score); free(S->lut8);
    free(S);
}

void dec_reset(State *S) { S->T = 0; }
void dec_crop(State *S, int T) { if (T < S->T) S->T = T; }
int dec_len(const State *S) { return S->T; }
void dec_set_threads(int t) { omp_set_num_threads(t); }

static void fwd_chunk(const Model *M, State *S, const int32_t *toks, int N, float *hid) {
    const int d = M->d, nh = M->n_heads, nkv = M->n_kv, hd = M->hd, T0 = S->T, mT = M->max_T, inter = M->inter;
    const int rep = nh / nkv, qd = nh * hd, kd = nkv * hd;
    const float eps = M->eps, scale = 1.f / sqrtf((float)hd);
    float *h = S->h, *xn = S->xn;
    for (int n = 0; n < N; n++) {
        const uint16_t *row = M->embed + (size_t)toks[n] * d;
        for (int i = 0; i < d; i++) h[(size_t)n * d + i] = bf2f(row[i]);
    }
    for (int l = 0; l < M->n_layers; l++) {
        const Layer *L = &M->layers[l];
        float *Kl = S->Kc + (size_t)l * nkv * mT * hd, *Vl = S->Vc + (size_t)l * nkv * mT * hd;
        for (int n = 0; n < N; n++) rms(h + (size_t)n * d, L->n1, eps, d, xn + (size_t)n * d);
        proj(&L->q, xn, N, S->q, S->codes);
        proj(&L->k, xn, N, S->k, S->codes);
        proj(&L->v, xn, N, S->v, S->codes);
        for (int n = 0; n < N; n++) {
            int pos = T0 + n;
            const float *cs = S->cos + (size_t)pos * (hd / 2), *sn = S->sin + (size_t)pos * (hd / 2);
            for (int a = 0; a < nh; a++) {
                float *qh = S->q + (size_t)n * qd + a * hd;
                rms(qh, L->qn, eps, hd, qh); rope(qh, hd, cs, sn);
            }
            for (int g = 0; g < nkv; g++) {
                float *dst = Kl + ((size_t)g * mT + pos) * hd;
                rms(S->k + (size_t)n * kd + g * hd, L->kn, eps, hd, dst); rope(dst, hd, cs, sn);
                memcpy(Vl + ((size_t)g * mT + pos) * hd, S->v + (size_t)n * kd + g * hd, sizeof(float) * hd);
            }
        }
        #pragma omp parallel for collapse(2) schedule(static)
        for (int n = 0; n < N; n++)
            for (int a = 0; a < nh; a++) {
                const int g = a / rep, tn = T0 + n + 1;
                const float *qh = S->q + (size_t)n * qd + a * hd;
                const float *Kg = Kl + (size_t)g * mT * hd, *Vg = Vl + (size_t)g * mT * hd;
                float sc[MAXT];
                float mx = -1e30f;
                for (int t = 0; t < tn; t++) {
                    const float *kt = Kg + (size_t)t * hd;
                    float dot = 0.f;
                    #pragma omp simd reduction(+:dot)
                    for (int i = 0; i < hd; i++) dot += qh[i] * kt[i];
                    sc[t] = dot * scale; if (sc[t] > mx) mx = sc[t];
                }
                float sum = 0.f;
                #pragma omp simd reduction(+:sum)
                for (int t = 0; t < tn; t++) { sc[t] = fexp(sc[t] - mx); sum += sc[t]; }
                float *out = S->att + (size_t)n * qd + a * hd;
                memset(out, 0, sizeof(float) * hd);
                const float inv = 1.f / sum;
                for (int t = 0; t < tn; t++) {
                    const float w = sc[t] * inv; const float *vt = Vg + (size_t)t * hd;
                    #pragma omp simd
                    for (int i = 0; i < hd; i++) out[i] += w * vt[i];
                }
            }
        proj(&L->o, S->att, N, S->o, S->codes);
        #pragma omp simd
        for (int i = 0; i < N * d; i++) h[i] += S->o[i];
        for (int n = 0; n < N; n++) rms(h + (size_t)n * d, L->n2, eps, d, xn + (size_t)n * d);
        proj(&L->gate, xn, N, S->gate, S->codes);
        proj(&L->up, xn, N, S->up, S->codes);
        #pragma omp simd
        for (int i = 0; i < N * inter; i++) { float gx = S->gate[i]; S->gate[i] = gx / (1.f + fexp(-gx)) * S->up[i]; }
        proj(&L->down, S->gate, N, S->mlp, S->codes);
        #pragma omp simd
        for (int i = 0; i < N * d; i++) h[i] += S->mlp[i];
    }
    for (int n = 0; n < N; n++) rms(h + (size_t)n * d, M->norm, eps, d, hid + (size_t)n * d);
    S->T += N;
}

// Append N tokens to the cache. hid receives the final hidden state of the last `keep` of them.
void dec_forward(const Model *M, State *S, const int32_t *toks, int N, float *hid, int keep) {
    float tmp[CH * 8192];
    for (int off = 0; off < N; off += CH) {
        int n = N - off < CH ? N - off : CH;
        fwd_chunk(M, S, toks + off, n, tmp);
        for (int i = 0; i < n; i++) {
            int from_end = N - (off + i);                       // 1 = last token
            if (from_end <= keep) memcpy(hid + (size_t)(keep - from_end) * M->d, tmp + (size_t)i * M->d, sizeof(float) * M->d);
        }
    }
}

// Full-vocabulary logits of N hidden states through the bf16 output matrix.
void dec_logits(const Model *M, const float *hid, int N, float *logits) {
    for (int off = 0; off < N; off += CH) {
        int n = N - off < CH ? N - off : CH;
        bf16_any(hid + (size_t)off * M->d, n, M->d, M->V, M->Wh, logits + (size_t)off * M->V);
    }
}

static void softmax(const float *lg, int V, float *p) {
    float mx = -1e30f;
    #pragma omp simd reduction(max:mx)
    for (int i = 0; i < V; i++) mx = lg[i] > mx ? lg[i] : mx;
    float sum = 0.f;
    #pragma omp simd reduction(+:sum)
    for (int i = 0; i < V; i++) { p[i] = fexp(lg[i] - mx); sum += p[i]; }
    const float inv = 1.f / sum;
    #pragma omp simd
    for (int i = 0; i < V; i++) p[i] *= inv;
}

static inline double rnd(uint64_t *s) {                         // xorshift64*, uniform in [0, 1)
    uint64_t x = *s; x ^= x >> 12; x ^= x << 25; x ^= x >> 27; *s = x;
    return (double)((x * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / 9007199254740992.0);
}

// Sample an index from non-negative weights w[0..V) (any total). Two levels so the scan is short.
static int sample(const float *w, int V, uint64_t *rng) {
    enum { B = 1024 };
    int nb = (V + B - 1) / B;
    double bs[(V + B - 1) / B + 1];
    double tot = 0.0;
    for (int b = 0; b < nb; b++) {
        int e = (b + 1) * B < V ? (b + 1) * B : V;
        float a = 0.f;
        #pragma omp simd reduction(+:a)
        for (int i = b * B; i < e; i++) a += w[i];
        bs[b] = a; tot += a;
    }
    double u = rnd(rng) * tot;
    int b = 0;
    while (b < nb - 1 && u >= bs[b]) { u -= bs[b]; b++; }
    int e = (b + 1) * B < V ? (b + 1) * B : V, last = b * B;
    for (int i = b * B; i < e; i++) {
        if (w[i] > 0.f) { last = i; if (u < w[i]) return i; u -= w[i]; }
    }
    return last;
}

// The drafter's proposal distribution for one hidden state, written densely into q[V].
// With the lookup head only the shortlist is non-zero; idx/nidx record it so it can be cleared.
static void draft_dist(const Model *D, State *S, const float *hid, float *q, float *lg, int32_t *idx, int *nidx) {
    if (D->head_kind == H_PQ) {
        float sl[8192];
        int n = pqhead_fwd(hid, D->V, D->d, D->hC, D->hL, D->hP, D->hscale, D->hcodes, D->Wh, D->hk, idx, sl, S->score, S->lut8);
        float p[8192];
        softmax(sl, n, p);
        for (int i = 0; i < n; i++) q[idx[i]] = p[i];
        *nidx = n;
    } else {
        bf16_fwd(hid, 1, D->d, D->V, D->Wh, lg);
        softmax(lg, D->V, q);
        *nidx = -1;
    }
}

// stats: [0] seconds total, [1] seconds drafting, [2] seconds verifying, [3] tokens generated,
//        [4] rounds, [5] drafted tokens accepted, [6] draft steps
void dec_spec(const Model *Tm, State *Ts, const Model *Dm, State *Ds, const int32_t *prompt, int P, int n_new,
              int gamma, uint64_t seed, double *stats, int32_t *seq) {
    const int V = Tm->V;
    float *qs = calloc((size_t)gamma * V, sizeof(float));
    float *ps = malloc(sizeof(float) * (size_t)(gamma + 1) * V);
    float *lg = malloc(sizeof(float) * (size_t)(gamma + 1) * V);
    float *res = malloc(sizeof(float) * V);
    float *hid = malloc(sizeof(float) * (size_t)(gamma + 1) * (Tm->d > Dm->d ? Tm->d : Dm->d));
    int32_t *idx = malloc(sizeof(int32_t) * (size_t)gamma * 8192);
    int nidx[64];
    int32_t xs[64], toks[128];
    uint64_t rng = seed * 0x9E3779B97F4A7C15ULL + 0x1234567ULL; if (!rng) rng = 1;
    dec_reset(Ts); dec_reset(Ds);
    dec_forward(Tm, Ts, prompt, P - 1, hid, 0);
    dec_forward(Dm, Ds, prompt, P - 1, hid, 0);
    memcpy(seq, prompt, sizeof(int32_t) * P);
    int len = P; long rounds = 0, acc = 0, steps = 0; double td = 0, tv = 0;
    double t0 = omp_get_wtime();
    while (len < P + n_new) {
        double t = omp_get_wtime();
        int np = len - Ds->T;                                   // tokens the drafter has not seen yet (1 or 2)
        memcpy(toks, seq + Ds->T, sizeof(int32_t) * np);
        for (int i = 0; i < gamma; i++) {
            dec_forward(Dm, Ds, toks, np, hid, 1);
            draft_dist(Dm, Ds, hid, qs + (size_t)i * V, lg, idx + (size_t)i * 8192, &nidx[i]);
            xs[i] = sample(qs + (size_t)i * V, V, &rng);
            toks[0] = xs[i]; np = 1; steps++;
        }
        td += omp_get_wtime() - t; t = omp_get_wtime();
        int nt = len - Ts->T;                                   // 1
        memcpy(toks, seq + Ts->T, sizeof(int32_t) * nt);
        memcpy(toks + nt, xs, sizeof(int32_t) * gamma);
        dec_forward(Tm, Ts, toks, nt + gamma, hid, gamma + 1);
        dec_logits(Tm, hid, gamma + 1, lg);
        #pragma omp parallel for schedule(static)
        for (int i = 0; i <= gamma; i++) softmax(lg + (size_t)i * V, V, ps + (size_t)i * V);
        tv += omp_get_wtime() - t;
        int k = 0;
        while (k < gamma) {
            float pp = ps[(size_t)k * V + xs[k]], qq = qs[(size_t)k * V + xs[k]];
            if (rnd(&rng) < (double)(pp / qq)) k++; else break;
        }
        int y;
        if (k < gamma) {
            const float *p = ps + (size_t)k * V, *q = qs + (size_t)k * V;
            #pragma omp simd
            for (int i = 0; i < V; i++) { float r = p[i] - q[i]; res[i] = r > 0.f ? r : 0.f; }
            y = sample(res, V, &rng);
        } else {
            y = sample(ps + (size_t)gamma * V, V, &rng);
        }
        for (int i = 0; i < gamma; i++)                         // clear the proposals of this round
            if (nidx[i] >= 0) for (int j = 0; j < nidx[i]; j++) qs[(size_t)i * V + idx[(size_t)i * 8192 + j]] = 0.f;
        memcpy(seq + len, xs, sizeof(int32_t) * k); len += k; seq[len++] = y;
        rounds++; acc += k;
        dec_crop(Ts, len - 1); dec_crop(Ds, len - 1);
    }
    stats[0] = omp_get_wtime() - t0; stats[1] = td; stats[2] = tv; stats[3] = len - P; stats[4] = rounds; stats[5] = acc; stats[6] = steps;
    free(qs); free(ps); free(lg); free(res); free(hid); free(idx);
}

// The target alone: stats[0] seconds, stats[3] tokens generated.
void dec_ar(const Model *Tm, State *Ts, const int32_t *prompt, int P, int n_new, uint64_t seed, double *stats, int32_t *seq) {
    const int V = Tm->V;
    float *p = malloc(sizeof(float) * V), *lg = malloc(sizeof(float) * V), *hid = malloc(sizeof(float) * Tm->d);
    uint64_t rng = seed * 0x9E3779B97F4A7C15ULL + 0x1234567ULL; if (!rng) rng = 1;
    dec_reset(Ts);
    dec_forward(Tm, Ts, prompt, P - 1, hid, 0);
    memcpy(seq, prompt, sizeof(int32_t) * P);
    int len = P;
    double t0 = omp_get_wtime();
    while (len < P + n_new) {
        dec_forward(Tm, Ts, seq + len - 1, 1, hid, 1);
        dec_logits(Tm, hid, 1, lg);
        softmax(lg, V, p);
        seq[len++] = sample(p, V, &rng);
    }
    stats[0] = omp_get_wtime() - t0; stats[1] = 0; stats[2] = stats[0]; stats[3] = len - P; stats[4] = len - P; stats[5] = 0; stats[6] = 0;
    free(p); free(lg); free(hid);
}
