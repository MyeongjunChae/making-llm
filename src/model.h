/* model.h -- the GPT itself: config, parameters, forward, backward. */
#ifndef MODEL_H
#define MODEL_H

#include "tensor.h"
#include "tokenizer.h"

typedef struct {
    int   vocab_size;
    int   ctx_len;
    int   emb_dim;
    int   n_heads;
    int   n_layers;
    int   hidden_dim;   /* 4 * emb_dim */
    float eps;
    float drop_rate;
    int   use_wo;       /* 1 = GPT-2 output projection, 0 = the article's model */
} GPTConfig;

/* The configuration from the article: 1,258,240 parameters. */
void gpt_config_default(GPTConfig *cfg);
long long gpt_config_num_params(const GPTConfig *cfg);

typedef struct {
    Param ln1_g, ln1_b;
    Param attn_wqkv;   /* [C, 3C] : Q | K | V fused, no bias (matches the article) */
    Param attn_wo;     /* [C, C]  */
    Param ln2_g, ln2_b;
    Param ffn_w1;      /* [C, 4C] */
    Param ffn_b1;      /* [4C]    */
    Param ffn_w2;      /* [4C, C] */
    Param ffn_b2;      /* [C]     */
} Block;

typedef struct {
    GPTConfig cfg;
    Param  wte;    /* [V, C] */
    Param  wpe;    /* [T, C] */
    Block *blocks;
    Param  lnf_g, lnf_b;
    Param  wout;   /* [C, V] */
    Param **registry;
    int     n_registry;
    long long n_params;
} GPT;

void gpt_init(GPT *m, const GPTConfig *cfg);
void gpt_free(GPT *m);
void gpt_zero_grad(GPT *m);

/* --------------------------------------------------------------------- */
/*  activations: one allocation for a fixed (batch, seq_len)              */
/* --------------------------------------------------------------------- */
typedef struct {
    int B, T, C, H, DH, V, L, HD;
    int   *idx;      /* [B*T] */
    int   *targets;  /* [B*T], may be NULL when sampling */

    float *encoded;  /* [B*T*C]   */
    unsigned char *emb_mask;

    float *ln1;      /* [L][B*T*C] */
    float *ln1_mean, *ln1_rstd;   /* [L][B*T] */
    float *qkv;      /* [L][B*T*3C] */
    float *att;      /* [L][B*H*T*T] softmax probabilities */
    float *attn;     /* [L][B*T*C]  concatenated heads */
    unsigned char *attn_mask;     /* [L][B*T*C] */
    float *attproj;  /* [L][B*T*C]  */

    float *resid;    /* [L+1][B*T*C] */
    float *x_mid;    /* [L][B*T*C] : resid[l] + attn, the input of LN2 */

    float *ln2;      /* [L][B*T*C] */
    float *ln2_mean, *ln2_rstd;   /* [L][B*T] */
    float *ffn_h;    /* [L][B*T*HD] pre-GELU  */
    float *ffn_g;    /* [L][B*T*HD] post-GELU */
    float *ffn_out;  /* [L][B*T*C]  */
    unsigned char *ffn_mask;      /* [L][B*T*C] */

    float *lnf;      /* [B*T*C] */
    float *lnf_mean, *lnf_rstd;   /* [B*T] */

    float *logits;   /* [B*T*V] */
    float *dlogits;  /* [B*T*V] */

    float  loss;
} Acts;

Acts *acts_create(const GPTConfig *cfg, int B, int T);
void  acts_free(Acts *a);

/* Forward pass.  Returns the mean cross-entropy loss, or 0 when targets==NULL. */
float gpt_forward(GPT *m, Acts *a);

/* Backward pass.  Accumulates into every Param's grad. */
void gpt_backward(GPT *m, Acts *a);

/* --------------------------------------------------------------------- */
/*  checkpoints: config + tokenizer + weights (+ optional AdamW state)    */
/* --------------------------------------------------------------------- */
/* exposed for the isolated attention gradient check */
void attn_forward_ref(float *out, float *att, const float *qkv,
                      int B, int T, int C, int H, float scale);
void attn_backward_ref(float *dqkv, const float *dattn, const float *att,
                       const float *qkv, int B, int T, int C, int H, float scale);

int gpt_save(const GPT *m, const Tokenizer *tk, const char *path,
             long long step, const float *adam_m, const float *adam_v);

/* Reads the header, initializes `m` from it and loads the weights.
 * `adam_m`/`adam_v` are malloc'ed and filled when present in the file. */
int gpt_load(GPT *m, Tokenizer *tk, const char *path, long long *step,
             float **adam_m, float **adam_v);

#endif /* MODEL_H */
