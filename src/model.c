#include "model.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECKPOINT_MAGIC "GPTCLM01"
#define CHECKPOINT_VERSION 1

/* ======================================================================= */
/*  config                                                                 */
/* ======================================================================= */

void gpt_config_default(GPTConfig *cfg) {
    cfg->vocab_size = 2048;
    cfg->ctx_len    = 64;
    cfg->emb_dim    = 128;
    cfg->n_heads    = 8;
    cfg->n_layers   = 4;
    cfg->hidden_dim = 4 * 128;
    cfg->eps        = 1e-5f;
    cfg->drop_rate  = 0.0f;
    /* The article stops at "concatenate the heads" and explicitly skips the
     * GPT-2 output projection (its own comment: "In real GPT-2 there's a
     * final W_o projection here... Skipping for now").  With use_wo = 0 the
     * block is 181,376 parameters and the model is exactly 1,258,240, the
     * number the article reports. */
    cfg->use_wo     = 0;
}

long long gpt_config_num_params(const GPTConfig *cfg) {
    const long long V = cfg->vocab_size, C = cfg->emb_dim, T = cfg->ctx_len;
    const long long HD = cfg->hidden_dim;
    long long per_block = 2 * C            /* ln1 g,b   */
                        + C * 3 * C        /* Wqkv      */
                        + (cfg->use_wo ? C * C : 0)  /* Wo */
                        + 2 * C            /* ln2 g,b   */
                        + C * HD + HD      /* w1, b1    */
                        + HD * C + C;      /* w2, b2    */
    return V * C + T * C + per_block * cfg->n_layers + 2 * C + C * V;
}

/* ======================================================================= */
/*  construction                                                           */
/* ======================================================================= */

static void add_param(GPT *m, Param *p) {
    m->registry[m->n_registry++] = p;
    m->n_params += p->size;
}

void gpt_init(GPT *m, const GPTConfig *cfg) {
    memset(m, 0, sizeof(*m));
    m->cfg = *cfg;

    const int C  = cfg->emb_dim;
    const int V  = cfg->vocab_size;
    const int T  = cfg->ctx_len;
    const int HD = cfg->hidden_dim;
    const int L  = cfg->n_layers;

    m->blocks = (Block *)calloc((size_t)L, sizeof(Block));
    m->registry = (Param **)calloc((size_t)(8 + 10 * L), sizeof(Param *));
    if ((cfg->n_layers > 0 && !m->blocks) || !m->registry) { fprintf(stderr, "fatal: oom in gpt_init\n"); exit(1); }

    const int wte_shape[2]  = { V, C };
    const int wpe_shape[2]  = { T, C };
    const int wout_shape[2] = { C, V };
    const int ln_shape[1]   = { C };
    const int qkv_shape[2]  = { C, 3 * C };
    const int wo_shape[2]   = { C, C };
    const int w1_shape[2]   = { C, HD };
    const int b1_shape[1]   = { HD };
    const int w2_shape[2]   = { HD, C };
    const int b2_shape[1]   = { C };

    param_alloc(&m->wte, "wte", 2, wte_shape, 1);
    param_alloc(&m->wpe, "wpe", 2, wpe_shape, 1);
    add_param(m, &m->wte);
    add_param(m, &m->wpe);

    for (int l = 0; l < L; l++) {
        Block *b = &m->blocks[l];
        char nm[48];

        snprintf(nm, sizeof(nm), "h%d.ln1_g", l); param_alloc(&b->ln1_g, nm, 1, ln_shape, 0);
        snprintf(nm, sizeof(nm), "h%d.ln1_b", l); param_alloc(&b->ln1_b, nm, 1, ln_shape, 0);
        snprintf(nm, sizeof(nm), "h%d.wqkv",  l); param_alloc(&b->attn_wqkv, nm, 2, qkv_shape, 1);
        if (cfg->use_wo) {
            snprintf(nm, sizeof(nm), "h%d.wo", l); param_alloc(&b->attn_wo, nm, 2, wo_shape, 1);
            param_init_normal(&b->attn_wo, 0.02f);
        } else {
            memset(&b->attn_wo, 0, sizeof(b->attn_wo));
        }
        snprintf(nm, sizeof(nm), "h%d.ln2_g", l); param_alloc(&b->ln2_g, nm, 1, ln_shape, 0);
        snprintf(nm, sizeof(nm), "h%d.ln2_b", l); param_alloc(&b->ln2_b, nm, 1, ln_shape, 0);
        snprintf(nm, sizeof(nm), "h%d.w1",    l); param_alloc(&b->ffn_w1, nm, 2, w1_shape, 1);
        snprintf(nm, sizeof(nm), "h%d.b1",    l); param_alloc(&b->ffn_b1, nm, 1, b1_shape, 0);
        snprintf(nm, sizeof(nm), "h%d.w2",    l); param_alloc(&b->ffn_w2, nm, 2, w2_shape, 1);
        snprintf(nm, sizeof(nm), "h%d.b2",    l); param_alloc(&b->ffn_b2, nm, 1, b2_shape, 0);

        param_init_ones(&b->ln1_g); param_init_zeros(&b->ln1_b);
        param_init_normal(&b->attn_wqkv, 0.02f);
        param_init_ones(&b->ln2_g); param_init_zeros(&b->ln2_b);
        param_init_normal(&b->ffn_w1, 0.02f);
        param_init_zeros(&b->ffn_b1);
        param_init_normal(&b->ffn_w2, 0.02f);
        param_init_zeros(&b->ffn_b2);

        add_param(m, &b->ln1_g);  add_param(m, &b->ln1_b);
        add_param(m, &b->attn_wqkv);
        if (cfg->use_wo) add_param(m, &b->attn_wo);
        add_param(m, &b->ln2_g);  add_param(m, &b->ln2_b);
        add_param(m, &b->ffn_w1); add_param(m, &b->ffn_b1);
        add_param(m, &b->ffn_w2); add_param(m, &b->ffn_b2);
    }

    param_alloc(&m->lnf_g, "lnf_g", 1, ln_shape, 0);
    param_alloc(&m->lnf_b, "lnf_b", 1, ln_shape, 0);
    param_alloc(&m->wout,  "wout",  2, wout_shape, 1);

    param_init_ones(&m->lnf_g);
    param_init_zeros(&m->lnf_b);

    add_param(m, &m->lnf_g);
    add_param(m, &m->lnf_b);
    add_param(m, &m->wout);

    /* weights that need a random start */
    param_init_normal(&m->wte, 0.02f);
    param_init_normal(&m->wpe, 0.02f);
    param_init_normal(&m->wout, 0.02f);
}

void gpt_free(GPT *m) {
    if (m->blocks) {
        for (int l = 0; l < m->cfg.n_layers; l++) {
            Block *b = &m->blocks[l];
            param_free(&b->ln1_g);  param_free(&b->ln1_b);
            param_free(&b->attn_wqkv);
            param_free(&b->attn_wo);
            param_free(&b->ln2_g);  param_free(&b->ln2_b);
            param_free(&b->ffn_w1); param_free(&b->ffn_b1);
            param_free(&b->ffn_w2); param_free(&b->ffn_b2);
        }
        free(m->blocks);
    }
    param_free(&m->wte);
    param_free(&m->wpe);
    param_free(&m->lnf_g);
    param_free(&m->lnf_b);
    param_free(&m->wout);
    free(m->registry);
    memset(m, 0, sizeof(*m));
}

void gpt_zero_grad(GPT *m) {
    for (int i = 0; i < m->n_registry; i++) param_zero_grad(m->registry[i]);
}

/* ======================================================================= */
/*  activations                                                            */
/* ======================================================================= */

static void *xcalloc(size_t count, size_t size) {
    void *p = calloc(count, size);
    if (!p) { fprintf(stderr, "fatal: out of memory\n"); exit(1); }
    return p;
}

Acts *acts_create(const GPTConfig *cfg, int B, int T) {
    Acts *a = (Acts *)xcalloc(1, sizeof(Acts));

    a->B = B; a->T = T;
    a->C = cfg->emb_dim;
    a->H = cfg->n_heads;
    a->DH = cfg->emb_dim / cfg->n_heads;
    a->V = cfg->vocab_size;
    a->L = cfg->n_layers;
    a->HD = cfg->hidden_dim;

    const size_t rows = (size_t)B * (size_t)T;
    const size_t C  = (size_t)a->C;
    const size_t HD = (size_t)a->HD;
    const size_t L  = (size_t)a->L;

    a->idx     = (int *)xcalloc(rows, sizeof(int));
    a->targets = (int *)xcalloc(rows, sizeof(int));

    a->encoded = (float *)xcalloc(rows * C, sizeof(float));
    a->emb_mask = (unsigned char *)xcalloc(rows * C, 1);

    a->ln1       = (float *)xcalloc(L * rows * C, sizeof(float));
    a->ln1_mean  = (float *)xcalloc(L * rows, sizeof(float));
    a->ln1_rstd  = (float *)xcalloc(L * rows, sizeof(float));
    a->qkv       = (float *)xcalloc(L * rows * 3 * C, sizeof(float));
    a->att       = (float *)xcalloc(L * (size_t)B * (size_t)a->H * (size_t)T * (size_t)T, sizeof(float));
    a->attn      = (float *)xcalloc(L * rows * C, sizeof(float));
    a->attn_mask = (unsigned char *)xcalloc(L * rows * C, 1);
    a->attproj   = (float *)xcalloc(L * rows * C, sizeof(float));
    a->resid     = (float *)xcalloc((L + 1) * rows * C, sizeof(float));
    a->x_mid     = (float *)xcalloc(L * rows * C, sizeof(float));

    a->ln2      = (float *)xcalloc(L * rows * C, sizeof(float));
    a->ln2_mean = (float *)xcalloc(L * rows, sizeof(float));
    a->ln2_rstd = (float *)xcalloc(L * rows, sizeof(float));
    a->ffn_h    = (float *)xcalloc(L * rows * HD, sizeof(float));
    a->ffn_g    = (float *)xcalloc(L * rows * HD, sizeof(float));
    a->ffn_out  = (float *)xcalloc(L * rows * C, sizeof(float));
    a->ffn_mask = (unsigned char *)xcalloc(L * rows * C, 1);

    a->lnf      = (float *)xcalloc(rows * C, sizeof(float));
    a->lnf_mean = (float *)xcalloc(rows, sizeof(float));
    a->lnf_rstd = (float *)xcalloc(rows, sizeof(float));

    a->logits  = (float *)xcalloc(rows * (size_t)a->V, sizeof(float));
    a->dlogits = (float *)xcalloc(rows * (size_t)a->V, sizeof(float));

    return a;
}

void acts_free(Acts *a) {
    if (!a) return;
    free(a->idx); free(a->targets);
    free(a->encoded); free(a->emb_mask);
    free(a->ln1); free(a->ln1_mean); free(a->ln1_rstd);
    free(a->qkv); free(a->att); free(a->attn); free(a->attn_mask);
    free(a->attproj); free(a->resid); free(a->x_mid);
    free(a->ln2); free(a->ln2_mean); free(a->ln2_rstd);
    free(a->ffn_h); free(a->ffn_g); free(a->ffn_out); free(a->ffn_mask);
    free(a->lnf); free(a->lnf_mean); free(a->lnf_rstd);
    free(a->logits); free(a->dlogits);
    free(a);
}

/* ======================================================================= */
/*  dropout                                                                */
/* ======================================================================= */

static void dropout_forward(float *out, unsigned char *mask, const float *x,
                            int n, float rate) {
    if (rate <= 0.0f) {
        memcpy(out, x, sizeof(float) * (size_t)n);
        if (mask) memset(mask, 1, (size_t)n);
        return;
    }
    const float scale = 1.0f / (1.0f - rate);
    for (int i = 0; i < n; i++) {
        const int keep = rng_uniform(0.0f, 1.0f) > rate;
        mask[i] = (unsigned char)keep;
        out[i]  = keep ? x[i] * scale : 0.0f;
    }
}

static void dropout_backward(float *dx, const float *dout,
                             const unsigned char *mask, int n, float rate) {
    if (rate <= 0.0f) {
        memcpy(dx, dout, sizeof(float) * (size_t)n);
        return;
    }
    const float scale = 1.0f / (1.0f - rate);
    for (int i = 0; i < n; i++) dx[i] = mask[i] ? dout[i] * scale : 0.0f;
}

/* ======================================================================= */
/*  causal multi-head attention                                            */
/* ======================================================================= */

/* qkv holds Q|K|V fused on the last axis: [B, T, 3C].
 * att receives the post-softmax probabilities [B, H, T, T]. */
static void attention_forward(float *out, float *att, const float *qkv,
                              int B, int T, int C, int H, float scale) {
    const int DH = C / H;
    int bh;

#pragma omp parallel for schedule(static) if (B * H > 1)
    for (bh = 0; bh < B * H; bh++) {
        const int b = bh / H;
        const int h = bh % H;

        const float *q = qkv + (size_t)b * T * 3 * C + (size_t)h * DH;
        const float *k = q + C;
        const float *v = q + 2 * C;

        float *P = att + (size_t)bh * T * T;
        memset(P, 0, sizeof(float) * (size_t)T * (size_t)T);

        float *o = out + (size_t)b * T * C + (size_t)h * DH;

        float *scores = (float *)malloc(sizeof(float) * (size_t)T);
        if (!scores) { fprintf(stderr, "fatal: oom in attention_forward\n"); exit(1); }

        for (int t1 = 0; t1 < T; t1++) {
            const float *q1 = q + (size_t)t1 * 3 * C;

            float mx = -1e30f;
            for (int t2 = 0; t2 <= t1; t2++) {
                const float *k2 = k + (size_t)t2 * 3 * C;
                float acc = 0.0f;
                for (int d = 0; d < DH; d++) acc += q1[d] * k2[d];
                acc *= scale;
                scores[t2] = acc;
                if (acc > mx) mx = acc;
            }

            double sum = 0.0;
            for (int t2 = 0; t2 <= t1; t2++) {
                const float e = expf(scores[t2] - mx);
                scores[t2] = e;
                sum += (double)e;
            }
            const float inv = (float)(1.0 / sum);

            float *Prow = P + (size_t)t1 * T;
            for (int t2 = 0; t2 <= t1; t2++) Prow[t2] = scores[t2] * inv;

            float *o1 = o + (size_t)t1 * C;
            for (int d = 0; d < DH; d++) o1[d] = 0.0f;
            for (int t2 = 0; t2 <= t1; t2++) {
                const float p  = Prow[t2];
                const float *v2 = v + (size_t)t2 * 3 * C;
                for (int d = 0; d < DH; d++) o1[d] += p * v2[d];
            }
        }
        free(scores);
    }
}

static void attention_backward(float *dqkv, const float *dattn, const float *att,
                               const float *qkv, int B, int T, int C, int H,
                               float scale) {
    const int DH = C / H;
    memset(dqkv, 0, sizeof(float) * (size_t)B * (size_t)T * 3 * (size_t)C);
    int bh;

#pragma omp parallel for schedule(static) if (B * H > 1)
    for (bh = 0; bh < B * H; bh++) {
        const int b = bh / H;
        const int h = bh % H;

        const float *q = qkv + (size_t)b * T * 3 * C + (size_t)h * DH;
        const float *k = q + C;
        const float *v = q + 2 * C;

        float *dq = dqkv + (size_t)b * T * 3 * C + (size_t)h * DH;
        float *dk = dq + C;
        float *dv = dq + 2 * C;

        const float *P  = att   + (size_t)bh * T * T;
        const float *dO = dattn + (size_t)b * T * C + (size_t)h * DH;

        float *dP = (float *)malloc(sizeof(float) * (size_t)T);
        float *dS = (float *)malloc(sizeof(float) * (size_t)T);
        if (!dP || !dS) { fprintf(stderr, "fatal: oom in attention_backward\n"); exit(1); }

        for (int t1 = 0; t1 < T; t1++) {
            const float *dO1  = dO + (size_t)t1 * C;
            const float *Prow = P  + (size_t)t1 * T;

            /* dP[t2] = dO1 . v[t2] ;  dot = sum_t2 dP[t2] * P[t2] */
            float dot = 0.0f;
            for (int t2 = 0; t2 <= t1; t2++) {
                const float *v2 = v + (size_t)t2 * 3 * C;
                float acc = 0.0f;
                for (int d = 0; d < DH; d++) acc += dO1[d] * v2[d];
                dP[t2] = acc;
                dot += acc * Prow[t2];
            }

            /* softmax backward: dS = P * (dP - sum(dP*P)) */
            for (int t2 = 0; t2 <= t1; t2++) dS[t2] = Prow[t2] * (dP[t2] - dot);

            const float *q1 = q + (size_t)t1 * 3 * C;
            float *dq1 = dq + (size_t)t1 * 3 * C;

            for (int d = 0; d < DH; d++) {
                float acc = 0.0f;
                for (int t2 = 0; t2 <= t1; t2++) {
                    const float *k2 = k + (size_t)t2 * 3 * C;
                    acc += dS[t2] * k2[d];
                }
                dq1[d] += acc * scale;
            }

            for (int t2 = 0; t2 <= t1; t2++) {
                float *dk2 = dk + (size_t)t2 * 3 * C;
                float *dv2 = dv + (size_t)t2 * 3 * C;
                const float ds = dS[t2] * scale;
                for (int d = 0; d < DH; d++) {
                    dk2[d] += ds * q1[d];
                    dv2[d] += Prow[t2] * dO1[d];
                }
            }
        }
        free(dP);
        free(dS);
    }
}

void attn_forward_ref(float *out, float *att, const float *qkv,
                      int B, int T, int C, int H, float scale) {
    attention_forward(out, att, qkv, B, T, C, H, scale);
}

void attn_backward_ref(float *dqkv, const float *dattn, const float *att,
                       const float *qkv, int B, int T, int C, int H, float scale) {
    attention_backward(dqkv, dattn, att, qkv, B, T, C, H, scale);
}

/* ======================================================================= */
/*  forward                                                                */
/* ======================================================================= */

float gpt_forward(GPT *m, Acts *a) {
    const GPTConfig *cfg = &m->cfg;
    const int B = a->B, T = a->T, C = a->C, V = a->V, L = a->L, H = a->H, HD = a->HD;
    const size_t rows = (size_t)B * (size_t)T;
    const float rate = cfg->drop_rate;
    const float scale = 1.0f / sqrtf((float)a->DH);

    /* --- token + position embeddings ---------------------------------- */
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            const int tok = a->idx[(size_t)b * T + t];
            float *e = a->encoded + ((size_t)b * T + t) * C;
            memcpy(e, m->wte.data + (size_t)tok * C, sizeof(float) * (size_t)C);
            const float *pe = m->wpe.data + (size_t)t * C;
            for (int d = 0; d < C; d++) e[d] += pe[d];
        }
    }

    float *x = a->resid;
    dropout_forward(x, a->emb_mask, a->encoded, (int)(rows * C), rate);

    /* --- transformer blocks ------------------------------------------- */
    for (int l = 0; l < L; l++) {
        Block *blk = &m->blocks[l];

        float *ln1      = a->ln1      + (size_t)l * rows * C;
        float *ln1_mean = a->ln1_mean + (size_t)l * rows;
        float *ln1_rstd = a->ln1_rstd + (size_t)l * rows;
        float *qkv      = a->qkv      + (size_t)l * rows * 3 * C;
        float *att      = a->att      + (size_t)l * (size_t)B * H * T * T;
        float *attn     = a->attn     + (size_t)l * rows * C;
        unsigned char *amask = a->attn_mask + (size_t)l * rows * C;
        float *attproj  = a->attproj  + (size_t)l * rows * C;

        layernorm_forward(ln1, ln1_mean, ln1_rstd, x,
                          blk->ln1_g.data, blk->ln1_b.data, (int)rows, C, cfg->eps);

        matmul_forward(qkv, ln1, blk->attn_wqkv.data, NULL, (int)rows, C, 3 * C);

        attention_forward(attn, att, qkv, B, T, C, H, scale);
        dropout_forward(attn, amask, attn, (int)(rows * C), rate);

        if (blk->attn_wo.size > 0)
            matmul_forward(attproj, attn, blk->attn_wo.data, NULL, (int)rows, C, C);
        else
            memcpy(attproj, attn, sizeof(float) * rows * C);

        /* Keep the post-attention residual in its own buffer: it is the
         * input of LN2 and the backward pass needs that exact snapshot.
         * resid[l+1] is only written once, after the feed forward add. */
        float *x_mid  = a->x_mid + (size_t)l * rows * C;
        float *x_next = a->resid + (size_t)(l + 1) * rows * C;
        add_forward(x_mid, x, attproj, (int)(rows * C));

        /* --- feed forward --------------------------------------------- */
        float *ln2      = a->ln2      + (size_t)l * rows * C;
        float *ln2_mean = a->ln2_mean + (size_t)l * rows;
        float *ln2_rstd = a->ln2_rstd + (size_t)l * rows;
        float *ffn_h    = a->ffn_h    + (size_t)l * rows * HD;
        float *ffn_g    = a->ffn_g    + (size_t)l * rows * HD;
        float *ffn_out  = a->ffn_out  + (size_t)l * rows * C;
        unsigned char *fmask = a->ffn_mask + (size_t)l * rows * C;

        layernorm_forward(ln2, ln2_mean, ln2_rstd, x_mid,
                          blk->ln2_g.data, blk->ln2_b.data, (int)rows, C, cfg->eps);

        matmul_forward(ffn_h, ln2, blk->ffn_w1.data, blk->ffn_b1.data,
                       (int)rows, C, HD);
        gelu_forward(ffn_g, ffn_h, (int)(rows * HD));
        matmul_forward(ffn_out, ffn_g, blk->ffn_w2.data, blk->ffn_b2.data,
                       (int)rows, HD, C);
        dropout_forward(ffn_out, fmask, ffn_out, (int)(rows * C), rate);

        add_forward(x_next, x_mid, ffn_out, (int)(rows * C));

        x = x_next;
    }

    /* --- final norm + unembedding ------------------------------------- */
    layernorm_forward(a->lnf, a->lnf_mean, a->lnf_rstd, x,
                      m->lnf_g.data, m->lnf_b.data, (int)rows, C, cfg->eps);

    matmul_forward(a->logits, a->lnf, m->wout.data, NULL, (int)rows, C, V);

    if (a->targets) {
        a->loss = crossentropy_forward(a->dlogits, a->logits, a->targets,
                                       (int)rows, V);
        return a->loss;
    }
    a->loss = 0.0f;
    return 0.0f;
}

/* ======================================================================= */
/*  backward                                                               */
/* ======================================================================= */

void gpt_backward(GPT *m, Acts *a) {
    const GPTConfig *cfg = &m->cfg;
    const int B = a->B, T = a->T, C = a->C, V = a->V, L = a->L, H = a->H, HD = a->HD;
    const size_t rows = (size_t)B * (size_t)T;
    const float rate = cfg->drop_rate;
    const float scale = 1.0f / sqrtf((float)a->DH);

    float *dx    = (float *)malloc(sizeof(float) * rows * C);
    float *dtmp  = (float *)malloc(sizeof(float) * rows * C);
    float *dacc  = (float *)malloc(sizeof(float) * rows * C);
    float *dln   = (float *)malloc(sizeof(float) * rows * C);
    float *dhd   = (float *)malloc(sizeof(float) * rows * HD);
    float *dqkv  = (float *)malloc(sizeof(float) * rows * 3 * C);
    if (!dx || !dtmp || !dacc || !dln || !dhd || !dqkv) { fprintf(stderr, "fatal: oom in backward\n"); exit(1); }

    /* logits = lnf @ wout */
    matmul_backward(dln, m->wout.grad, NULL, a->dlogits, a->lnf, m->wout.data,
                    (int)rows, C, V);

    /* lnf = LayerNorm(resid[L]) */
    {
        float *xL = a->resid + (size_t)L * rows * C;
        layernorm_backward(dx, m->lnf_g.grad, m->lnf_b.grad, dln, xL,
                           m->lnf_g.data, a->lnf_mean, a->lnf_rstd, (int)rows, C);
    }

    for (int l = L - 1; l >= 0; l--) {
        Block *blk = &m->blocks[l];

        float *ln1      = a->ln1      + (size_t)l * rows * C;
        float *ln1_mean = a->ln1_mean + (size_t)l * rows;
        float *ln1_rstd = a->ln1_rstd + (size_t)l * rows;
        float *qkv      = a->qkv      + (size_t)l * rows * 3 * C;
        float *att      = a->att      + (size_t)l * (size_t)B * H * T * T;
        float *attn     = a->attn     + (size_t)l * rows * C;
        unsigned char *amask = a->attn_mask + (size_t)l * rows * C;
        float *attproj  = a->attproj  + (size_t)l * rows * C;

        float *ln2      = a->ln2      + (size_t)l * rows * C;
        float *ln2_mean = a->ln2_mean + (size_t)l * rows;
        float *ln2_rstd = a->ln2_rstd + (size_t)l * rows;
        float *ffn_h    = a->ffn_h    + (size_t)l * rows * HD;
        float *ffn_g    = a->ffn_g    + (size_t)l * rows * HD;
        float *ffn_out  = a->ffn_out  + (size_t)l * rows * C;
        unsigned char *fmask = a->ffn_mask + (size_t)l * rows * C;

        float *x_prev = a->resid + (size_t)l * rows * C;
        float *x_mid  = a->x_mid + (size_t)l * rows * C;

        /* ---- feed forward branch: x_next = x_mid + ffn_out ----------- */
        /* On entry dx = d(resid[l+1]) = d(x_next).  The residual split
         * sends that same gradient to x_mid and to ffn_out, so the LN2
         * branch has to be *added* to it, not written over it. */
        dropout_backward(dtmp, dx, fmask, (int)(rows * C), rate);
        matmul_backward(dhd, blk->ffn_w2.grad, blk->ffn_b2.grad, dtmp, ffn_g,
                        blk->ffn_w2.data, (int)rows, HD, C);
        gelu_backward(dhd, dhd, ffn_h, (int)(rows * HD));
        matmul_backward(dln, blk->ffn_w1.grad, blk->ffn_b1.grad, dhd, ln2,
                        blk->ffn_w1.data, (int)rows, C, HD);
        layernorm_backward(dacc, blk->ln2_g.grad, blk->ln2_b.grad, dln, x_mid,
                           blk->ln2_g.data, ln2_mean, ln2_rstd, (int)rows, C);
        for (int i = 0; i < (int)(rows * C); i++) dx[i] += dacc[i];
        /* now dx = d(x_mid) = d(x_prev) + d(attproj) */

        /* ---- attention branch: x_mid = x_prev + attproj -------------- */
        /* attproj = dropout(attn) @ Wo, so the projection backward runs
         * first and the dropout backward is applied to its input gradient. */
        if (blk->attn_wo.size > 0) {
            matmul_backward(dln, blk->attn_wo.grad, NULL, dx, attn,
                            blk->attn_wo.data, (int)rows, C, C);
        } else {
            memcpy(dln, dx, sizeof(float) * rows * C);
        }
        if (rate > 0.0f) dropout_backward(dln, dln, amask, (int)(rows * C), rate);
        attention_backward(dqkv, dln, att, qkv, B, T, C, H, scale);
        matmul_backward(dtmp, blk->attn_wqkv.grad, NULL, dqkv, ln1,
                        blk->attn_wqkv.data, (int)rows, C, 3 * C);
        layernorm_backward(dacc, blk->ln1_g.grad, blk->ln1_b.grad, dtmp, x_prev,
                           blk->ln1_g.data, ln1_mean, ln1_rstd, (int)rows, C);
        for (int i = 0; i < (int)(rows * C); i++) dx[i] += dacc[i];
        /* now dx = d(x_prev) = d(resid[l]), the input of the next block */
    }

    /* ---- embeddings --------------------------------------------------- */
    if (rate > 0.0f) dropout_backward(dx, dx, a->emb_mask, (int)(rows * C), rate);

    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            const int tok = a->idx[(size_t)b * T + t];
            const float *de = dx + ((size_t)b * T + t) * C;
            float *gw = m->wte.grad + (size_t)tok * C;
            float *gp = m->wpe.grad + (size_t)t * C;
            for (int d = 0; d < C; d++) {
                gw[d] += de[d];
                gp[d] += de[d];
            }
        }
    }

    free(dx); free(dtmp); free(dacc); free(dln); free(dhd); free(dqkv);
}

/* ======================================================================= */
/*  checkpoint I/O                                                         */
/* ======================================================================= */

int gpt_save(const GPT *m, const Tokenizer *tk, const char *path,
             long long step, const float *adam_m, const float *adam_v) {
    FILE *f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "gpt_save: cannot open %s\n", path); return -1; }

    fwrite(CHECKPOINT_MAGIC, 1, 8, f);
    int version = CHECKPOINT_VERSION;
    fwrite(&version, sizeof(int), 1, f);

    const int ints[8] = {
        m->cfg.vocab_size, m->cfg.ctx_len, m->cfg.emb_dim,
        m->cfg.n_heads, m->cfg.n_layers, m->cfg.hidden_dim, tk->num_merges,
        m->cfg.use_wo
    };
    fwrite(ints, sizeof(int), 8, f);
    fwrite(&m->cfg.eps, sizeof(float), 1, f);
    fwrite(&step, sizeof(long long), 1, f);

    long long np = m->n_params;
    fwrite(&np, sizeof(long long), 1, f);

    for (int i = 0; i < tk->num_merges; i++) {
        const unsigned int pair[2] = { tk->merge_p0[i], tk->merge_p1[i] };
        fwrite(pair, sizeof(unsigned int), 2, f);
    }

    for (int i = 0; i < m->n_registry; i++) {
        const Param *p = m->registry[i];
        fwrite(p->data, sizeof(float), (size_t)p->size, f);
    }

    const int has_opt = (adam_m && adam_v) ? 1 : 0;
    fwrite(&has_opt, sizeof(int), 1, f);
    if (has_opt) {
        for (int i = 0; i < m->n_registry; i++) {
            const Param *p = m->registry[i];
            fwrite(adam_m, sizeof(float), (size_t)p->size, f);
            fwrite(adam_v, sizeof(float), (size_t)p->size, f);
            adam_m += p->size;
            adam_v += p->size;
        }
    }

    fclose(f);
    return 0;
}

int gpt_load(GPT *m, Tokenizer *tk, const char *path, long long *step,
             float **adam_m, float **adam_v) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "gpt_load: cannot open %s\n", path); return -1; }

    char magic[8];
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, CHECKPOINT_MAGIC, 8) != 0) {
        fprintf(stderr, "gpt_load: %s is not a checkpoint\n", path);
        fclose(f);
        return -1;
    }

    int version = 0;
    if (fread(&version, sizeof(int), 1, f) != 1 || version != CHECKPOINT_VERSION) {
        fprintf(stderr, "gpt_load: unsupported checkpoint version\n");
        fclose(f);
        return -1;
    }

    int ints[8];
    if (fread(ints, sizeof(int), 8, f) != 8) { fclose(f); return -1; }

    GPTConfig cfg;
    cfg.vocab_size = ints[0];
    cfg.ctx_len    = ints[1];
    cfg.emb_dim    = ints[2];
    cfg.n_heads    = ints[3];
    cfg.n_layers   = ints[4];
    cfg.hidden_dim = ints[5];
    cfg.drop_rate  = 0.0f;
    cfg.use_wo     = ints[7];
    const int num_merges = ints[6];

    if (fread(&cfg.eps, sizeof(float), 1, f) != 1) { fclose(f); return -1; }

    long long st = 0;
    if (fread(&st, sizeof(long long), 1, f) != 1) { fclose(f); return -1; }
    if (step) *step = st;

    long long np = 0;
    if (fread(&np, sizeof(long long), 1, f) != 1) { fclose(f); return -1; }

    /* tokenizer */
    memset(tk, 0, sizeof(*tk));
    tk->num_merges = num_merges;
    tk->vocab_size = 256 + num_merges;
    tk->merge_p0 = (unsigned int *)malloc(sizeof(unsigned int) * (size_t)(num_merges ? num_merges : 1));
    tk->merge_p1 = (unsigned int *)malloc(sizeof(unsigned int) * (size_t)(num_merges ? num_merges : 1));
    if (!tk->merge_p0 || !tk->merge_p1) { fclose(f); return -1; }

    for (int i = 0; i < num_merges; i++) {
        unsigned int pair[2];
        if (fread(pair, sizeof(unsigned int), 2, f) != 2) { fclose(f); return -1; }
        tk->merge_p0[i] = pair[0];
        tk->merge_p1[i] = pair[1];
    }
    tokenizer_build(tk);

    if (cfg.vocab_size != tk->vocab_size) {
        fprintf(stderr, "gpt_load: vocab mismatch in checkpoint\n");
        fclose(f);
        return -1;
    }

    gpt_init(m, &cfg);
    if (m->n_params != np) {
        fprintf(stderr, "gpt_load: parameter count mismatch (%lld vs %lld)\n", m->n_params, np);
        fclose(f);
        return -1;
    }

    for (int i = 0; i < m->n_registry; i++) {
        Param *p = m->registry[i];
        if (fread(p->data, sizeof(float), (size_t)p->size, f) != (size_t)p->size) {
            fclose(f);
            return -1;
        }
    }

    int has_opt = 0;
    if (fread(&has_opt, sizeof(int), 1, f) != 1) has_opt = 0;

    if (has_opt && adam_m && adam_v) {
        *adam_m = (float *)malloc(sizeof(float) * (size_t)m->n_params);
        *adam_v = (float *)malloc(sizeof(float) * (size_t)m->n_params);
        if (!*adam_m || !*adam_v) { fclose(f); return -1; }
        float *pm = *adam_m, *pv = *adam_v;
        for (int i = 0; i < m->n_registry; i++) {
            Param *p = m->registry[i];
            if (fread(pm, sizeof(float), (size_t)p->size, f) != (size_t)p->size) { fclose(f); return -1; }
            if (fread(pv, sizeof(float), (size_t)p->size, f) != (size_t)p->size) { fclose(f); return -1; }
            pm += p->size;
            pv += p->size;
        }
    }

    fclose(f);
    return 0;
}
