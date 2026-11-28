/* main.c -- command line entry point.
 *
 *   llm bpe       --data <corpus.txt> --merges N --out <prefix>
 *   llm train     --tokens <prefix.tokens.bin> --merges <prefix.merges.bin> ...
 *   llm sample    --ckpt <file> --prompt "ROMEO:" --tokens 200
 *   llm info      --ckpt <file> [--data <corpus.txt>]
 *   llm gradcheck
 */
#include "model.h"
#include "tokenizer.h"
#include "cli.h"

#include <math.h>

int cmd_train(int argc, char **argv);
int cmd_sample(int argc, char **argv);

/* ======================================================================= */
/*  bpe                                                                    */
/* ======================================================================= */

static unsigned char *read_file(const char *path, size_t *n_out) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return NULL; }
    fseek(f, 0, SEEK_END);
    const long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz < 0) { fclose(f); return NULL; }
    unsigned char *buf = (unsigned char *)malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return NULL; }
    if (sz > 0 && fread(buf, 1, (size_t)sz, f) != (size_t)sz) { free(buf); fclose(f); return NULL; }
    fclose(f);
    buf[sz] = '\0';
    *n_out = (size_t)sz;
    return buf;
}

static int cmd_bpe(int argc, char **argv) {
    const char *data   = arg_str(argc, argv, "--data", NULL);
    const char *prefix = arg_str(argc, argv, "--out", NULL);
    const int   merges = arg_int(argc, argv, "--merges", 1792);

    if (!data || !prefix) {
        fprintf(stderr, "usage: llm bpe --data <corpus.txt> --merges N --out <prefix>\n");
        return 1;
    }

    size_t n_bytes = 0;
    unsigned char *text = read_file(data, &n_bytes);
    if (!text) return 1;

    Tokenizer tk;
    int *tokens = NULL;
    int n_tokens = 0;

    const double t0 = now_seconds();
    if (bpe_train(text, n_bytes, merges, &tk, &tokens, &n_tokens) != 0) {
        fprintf(stderr, "bpe: training failed\n");
        return 1;
    }
    const double dt = now_seconds() - t0;

    char merges_path[1024], tokens_path[1024];
    snprintf(merges_path, sizeof(merges_path), "%s.merges.bin", prefix);
    snprintf(tokens_path, sizeof(tokens_path), "%s.tokens.bin", prefix);

    if (tokenizer_save(&tk, merges_path) != 0) return 1;

    FILE *f = fopen(tokens_path, "wb");
    if (!f) { fprintf(stderr, "cannot write %s\n", tokens_path); return 1; }
    fwrite(tokens, sizeof(int), (size_t)n_tokens, f);
    fclose(f);

    printf("corpus      : %s (%zu bytes)\n", data, n_bytes);
    printf("merges      : %d  (vocab %d)\n", tk.num_merges, tk.vocab_size);
    printf("tokens      : %d  (%.2fx compression)\n",
           n_tokens, n_bytes > 0 ? (double)n_bytes / (double)n_tokens : 0.0);
    printf("trained in  : %.1fs\n", dt);
    printf("wrote       : %s\n              %s\n", merges_path, tokens_path);
    printf("\nfirst merges (id: bytes):\n");
    for (int m = 0; m < tk.num_merges && m < 12; m++) {
        const int id = 256 + m;
        printf("  %4d -> \"", id);
        fwrite(tk.bytes[id], 1, (size_t)tk.len[id], stdout);
        printf("\"   (%u, %u)\n", tk.merge_p0[m], tk.merge_p1[m]);
    }

    free(tokens);
    tokenizer_free(&tk);
    free(text);
    return 0;
}

/* ======================================================================= */
/*  info                                                                   */
/* ======================================================================= */

static int cmd_info(int argc, char **argv) {
    const char *ckpt = arg_str(argc, argv, "--ckpt", "checkpoints/ckpt.bin");
    const char *data = arg_str(argc, argv, "--data", NULL);

    GPT gpt;
    Tokenizer tk;
    long long step = 0;
    if (gpt_load(&gpt, &tk, ckpt, &step, NULL, NULL) != 0) return 1;

    printf("checkpoint : %s\n", ckpt);
    printf("step       : %lld\n", step);
    printf("params     : %lld\n", gpt.n_params);
    printf("vocab      : %d\n", gpt.cfg.vocab_size);
    printf("ctx_len    : %d\n", gpt.cfg.ctx_len);
    printf("emb_dim    : %d\n", gpt.cfg.emb_dim);
    printf("n_heads    : %d  (d_head %d)\n", gpt.cfg.n_heads, gpt.cfg.emb_dim / gpt.cfg.n_heads);
    printf("n_layers   : %d\n", gpt.cfg.n_layers);
    printf("hidden_dim : %d\n", gpt.cfg.hidden_dim);

    if (data) {
        size_t n_bytes = 0;
        unsigned char *text = read_file(data, &n_bytes);
        if (!text) return 1;

        int n_ids = 0;
        int *ids = tokenizer_encode_alloc(&tk, text, n_bytes, &n_ids);
        if (!ids) { free(text); return 1; }

        const int T = gpt.cfg.ctx_len;
        const int B = 8;
        Acts *a = acts_create(&gpt.cfg, B, T);
        const int n_windows = (n_ids - 1 - T) / T + 1;
        int use = n_windows / B;
        if (use > 100) use = 100;
        if (use < 1) use = 1;

        double total = 0.0;
        for (int i = 0; i < use; i++) {
            for (int b = 0; b < B; b++) {
                const int s = (i * B + b) * T;
                if (s + T >= n_ids) break;
                for (int t = 0; t < T; t++) {
                    a->idx[(size_t)b * T + t]     = ids[s + t];
                    a->targets[(size_t)b * T + t] = ids[s + t + 1];
                }
            }
            total += (double)gpt_forward(&gpt, a);
        }
        const float loss = (float)(total / (double)use);
        printf("data       : %s (%zu bytes, %d tokens)\n", data, n_bytes, n_ids);
        printf("loss       : %.4f\n", loss);
        printf("perplexity : %.2f\n", expf(loss));

        acts_free(a);
        free(ids);
        free(text);
    }

    gpt_free(&gpt);
    tokenizer_free(&tk);
    return 0;
}

/* ======================================================================= */
/*  gradcheck: finite differences vs the analytic backward pass            */
/* ======================================================================= */

/* When dropout is on, two forwards of the same weights draw different masks,
 * so finite differences would measure mask noise instead of a gradient.  The
 * analytic gradient is defined for the mask that was actually used, so we
 * reseed immediately before every forward: the mask becomes a fixed function
 * of the weights, and the two numbers become comparable. */
static unsigned int g_fwd_seed = 0;

static float grad_forward(GPT *m, Acts *a) {
    if (g_fwd_seed) rng_seed(g_fwd_seed);
    return gpt_forward(m, a);
}

/* Same loss as gpt_forward, but summed in double.  Finite differences need
 * every bit of headroom we can get, because the loss is only ~4.15 and a
 * float32 ulp there is already 2.4e-7. */
static double loss_f64(GPT *m, Acts *a) {
    grad_forward(m, a);
    const int V = a->V;
    const int rows = a->B * a->T;
    double total = 0.0;
    for (int r = 0; r < rows; r++) {
        const float *lr = a->logits + (size_t)r * (size_t)V;
        float mx = lr[0];
        for (int i = 1; i < V; i++) if (lr[i] > mx) mx = lr[i];
        double sum = 0.0;
        for (int i = 0; i < V; i++) sum += exp((double)(lr[i] - mx));
        const int t = a->targets[r];
        total += -((double)(lr[t] - mx) - log(sum));
    }
    return total / (double)rows;
}
static int cmd_gradcheck(int argc, char **argv) {
    const int threads = arg_int(argc, argv, "--threads", 0);
    const int verbose = arg_flag(argc, argv, "--verbose");
    tensor_set_threads(threads);
    rng_seed(42);

    const int g_layers = arg_int(argc, argv, "--layers", 2);
    const int g_emb    = arg_int(argc, argv, "--emb", 16);
    const int g_heads  = arg_int(argc, argv, "--heads", 2);
    const int g_ctx    = arg_int(argc, argv, "--ctx", 8);
    const int g_batch  = arg_int(argc, argv, "--batch", 2);
    const float g_drop = arg_float(argc, argv, "--dropout", 0.0f);

    GPTConfig cfg;
    cfg.vocab_size = 64;
    cfg.ctx_len    = g_ctx;
    cfg.emb_dim    = g_emb;
    cfg.n_heads    = g_heads;
    cfg.n_layers   = g_layers;
    cfg.hidden_dim = 4 * g_emb;
    cfg.eps        = 1e-5f;
    cfg.drop_rate  = g_drop;
    cfg.use_wo     = arg_flag(argc, argv, "--use-wo") ? 1 : 0;

    /* Fix the dropout mask across every forward (see grad_forward). */
    g_fwd_seed = g_drop > 0.0f ? 777u : 0u;
    if (g_drop > 0.0f) printf("dropout %.2f, mask fixed with seed 777\n", (double)g_drop);

    GPT m;
    gpt_init(&m, &cfg);
    Acts *a = acts_create(&cfg, g_batch, g_ctx);
    for (int i = 0; i < g_batch * g_ctx; i++) {
        a->idx[i]     = rng_int(cfg.vocab_size);
        a->targets[i] = rng_int(cfg.vocab_size);
    }

    gpt_zero_grad(&m);
    grad_forward(&m, a);
    gpt_backward(&m, a);

    /* --- diagnostics: is the forward pass deterministic? ---------------- */
    {
        const float l1 = grad_forward(&m, a);
        const float l2 = grad_forward(&m, a);
        const float l3 = grad_forward(&m, a);
        printf("determinism: %.9f %.9f %.9f  (d12 %.3e, d23 %.3e)\n",
               l1, l2, l3, l1 - l2, l2 - l3);
    }

    const float h = 1e-3f;
    int checked = 0, failed = 0, skipped = 0;

    for (int pi = 0; pi < m.n_registry; pi++) {
        Param *p = m.registry[pi];
        const int probes[2] = { 0, p->size / 2 };

        for (int k = 0; k < 2; k++) {
            const int i = probes[k];
            const float orig = p->data[i];
            const float ana  = p->grad[i];

            p->data[i] = orig + h;
            const double l1 = loss_f64(&m, a);
            p->data[i] = orig - h;
            const double l2 = loss_f64(&m, a);
            p->data[i] = orig;

            const float num = (float)((l1 - l2) / (2.0 * (double)h));
            float denom = fabsf(ana) + fabsf(num);
            if (denom < 1e-6f) denom = 1e-6f;
            const float rel = fabsf(ana - num) / denom;

            /* A single coordinate with a gradient near zero cannot be
             * resolved in float32: (l1-l2) drowns in the ~2e-7 ulp of a
             * loss of order 4.  Report those separately instead of
             * calling them failures. */
            if (fabsf(ana) + fabsf(num) < 1e-3f) {
                skipped++;
                if (verbose)
                    printf("%-14s [%5d]  analytic %+10.5f   numeric %+10.5f   (too small)\n",
                           p->name, i, ana, num);
                continue;
            }

            if (rel > 0.05f) failed++;
            checked++;

            if (verbose || rel > 0.05f) {
                printf("%-14s [%5d]  analytic %+10.5f   numeric %+10.5f   rel %.4f%s\n",
                       p->name, i, ana, num, rel, rel > 0.05f ? "   <-- FAIL" : "");
            }
        }
    }

    /* --- directional derivatives ---------------------------------------
     * A single coordinate carries almost no signal, but a random sign
     * vector v does: sum_i g_i v_i is of order the total gradient mass,
     * so (L(w+hv) - L(w-hv)) / 2h is measurable to ~1e-4.  This checks
     * every parameter at once. */
    const float hd = arg_float(argc, argv, "--hd", 3e-4f);
    float *sign = (float *)malloc(sizeof(float) * (size_t)m.n_params);
    if (!sign) { fprintf(stderr, "fatal: oom in gradcheck\n"); return 1; }

    int dir_failed = 0;
    for (int trial = 0; trial < 6; trial++) {
        long long off = 0;
        double ana = 0.0;
        for (int pi = 0; pi < m.n_registry; pi++) {
            Param *p = m.registry[pi];
            for (int i = 0; i < p->size; i++) {
                const float s = (rng_int(2) ? 1.0f : -1.0f);
                sign[off + i] = s;
                ana += (double)p->grad[i] * (double)s;
            }
            off += p->size;
        }

        off = 0;
        for (int pi = 0; pi < m.n_registry; pi++) {
            Param *p = m.registry[pi];
            for (int i = 0; i < p->size; i++) p->data[i] += hd * sign[off + i];
            off += p->size;
        }
        const double l1 = loss_f64(&m, a);

        off = 0;
        for (int pi = 0; pi < m.n_registry; pi++) {
            Param *p = m.registry[pi];
            for (int i = 0; i < p->size; i++) p->data[i] -= 2.0f * hd * sign[off + i];
            off += p->size;
        }
        const double l2 = loss_f64(&m, a);

        off = 0;
        for (int pi = 0; pi < m.n_registry; pi++) {
            Param *p = m.registry[pi];
            for (int i = 0; i < p->size; i++) p->data[i] += hd * sign[off + i];
            off += p->size;
        }

        const double num = (l1 - l2) / (2.0 * (double)hd);
        const double den = fabs(ana) + fabs(num);
        const double rel = den < 1e-12 ? 0.0 : fabs(ana - num) / den;
        /* Central differences on a float32 forward have a fixed absolute
         * noise floor of a few 1e-4 no matter how large the derivative is,
         * so compare with atol + rtol, the way np.allclose does. */
        const double tol = 5e-3 + 0.01 * den;
        const int bad = fabs(ana - num) > tol;
        if (bad) dir_failed++;
        printf("dir %d  analytic %+12.6f   numeric %+12.6f   rel %.5f%s\n",
               trial, ana, num, rel, bad ? "   <-- FAIL" : "");
    }
    free(sign);

    printf("\ngradcheck: %d probes checked, %d failed, %d too small to resolve\n",
           checked, failed, skipped);
    printf("gradcheck: %d/6 directional derivatives failed\n", dir_failed);

    acts_free(a);
    gpt_free(&m);
    return (failed == 0 && dir_failed == 0) ? 0 : 1;
}

/* ======================================================================= */
/*  roundtrip: encode then decode a file and compare it byte for byte      */
/* ======================================================================= */

static int cmd_roundtrip(int argc, char **argv) {
    const char *merges = arg_str(argc, argv, "--merges", NULL);
    const char *data   = arg_str(argc, argv, "--data", NULL);
    if (!merges || !data) {
        fprintf(stderr, "usage: llm roundtrip --merges <f.merges.bin> --data <corpus.txt>\n");
        return 1;
    }

    Tokenizer tk;
    if (tokenizer_load(&tk, merges) != 0) return 1;

    size_t n_bytes = 0;
    unsigned char *text = read_file(data, &n_bytes);
    if (!text) return 1;

    const double t0 = now_seconds();
    int n_ids = 0;
    int *ids = tokenizer_encode_alloc(&tk, text, n_bytes, &n_ids);
    if (!ids) { fprintf(stderr, "encode failed\n"); return 1; }
    const double t_enc = now_seconds() - t0;

    int n_out = 0;
    unsigned char *back = tokenizer_decode_alloc(&tk, ids, n_ids, &n_out);
    if (!back) { fprintf(stderr, "decode failed\n"); return 1; }

    int first_diff = -1;
    const int same_len = (n_out == (int)n_bytes);
    const int cmp_len = same_len ? n_out : ((int)n_bytes < n_out ? (int)n_bytes : n_out);
    for (int i = 0; i < cmp_len; i++) {
        if (back[i] != text[i]) { first_diff = i; break; }
    }

    printf("bytes      : %d\n", (int)n_bytes);
    printf("tokens     : %d  (%.2fx)\n", n_ids,
           n_ids ? (double)n_bytes / (double)n_ids : 0.0);
    printf("decoded    : %d\n", n_out);
    printf("encode time: %.2fs\n", t_enc);
    if (same_len && first_diff < 0) {
        printf("roundtrip  : OK (byte-identical)\n");
    } else {
        printf("roundtrip  : MISMATCH (length %s, first diff at %d)\n",
               same_len ? "ok" : "differs", first_diff);
    }

    const int ok = (same_len && first_diff < 0);
    free(back);
    free(ids);
    free(text);
    tokenizer_free(&tk);
    return ok ? 0 : 1;
}

/* ======================================================================= */
/*  export: the article's weights.bin -- a bare strip of floats, no header */
/* ======================================================================= */

static int cmd_export(int argc, char **argv) {
    const char *ckpt = arg_str(argc, argv, "--ckpt", "checkpoints/gpt-1.26m.bin");
    const char *out  = arg_str(argc, argv, "--out", "weights.bin");

    GPT gpt;
    Tokenizer tk;
    long long step = 0;
    if (gpt_load(&gpt, &tk, ckpt, &step, NULL, NULL) != 0) return 1;

    FILE *f = fopen(out, "wb");
    if (!f) { fprintf(stderr, "export: cannot write %s\n", out); return 1; }

    long long written = 0;
    for (int i = 0; i < gpt.n_registry; i++) {
        const Param *p = gpt.registry[i];
        if (fwrite(p->data, sizeof(float), (size_t)p->size, f) != (size_t)p->size) {
            fprintf(stderr, "export: short write on %s\n", p->name);
            fclose(f);
            return 1;
        }
        written += p->size;
    }
    fclose(f);

    printf("params : %lld\n", written);
    printf("bytes  : %lld  (%lld x 4)\n", written * 4, written);
    printf("wrote  : %s\n", out);

    gpt_free(&gpt);
    tokenizer_free(&tk);
    return 0;
}

/* ======================================================================= */
/*  params: print the parameter budget without building the model          */
/* ======================================================================= */

static int cmd_params(int argc, char **argv) {
    GPTConfig cfg;
    gpt_config_default(&cfg);
    cfg.vocab_size = arg_int(argc, argv, "--vocab", cfg.vocab_size);
    cfg.ctx_len    = arg_int(argc, argv, "--ctx", cfg.ctx_len);
    cfg.emb_dim    = arg_int(argc, argv, "--emb", cfg.emb_dim);
    cfg.n_heads    = arg_int(argc, argv, "--heads", cfg.n_heads);
    cfg.n_layers   = arg_int(argc, argv, "--layers", cfg.n_layers);
    cfg.hidden_dim = arg_int(argc, argv, "--hidden", 4 * cfg.emb_dim);
    cfg.use_wo     = arg_flag(argc, argv, "--use-wo") ? 1 : 0;

    const long long V = cfg.vocab_size, C = cfg.emb_dim, T = cfg.ctx_len;
    const long long HD = cfg.hidden_dim;
    const long long mha = C * 3 * C + (cfg.use_wo ? C * C : 0);
    const long long ffn = C * HD + HD + HD * C + C;
    const long long per_block = mha + ffn + 4 * C;

    printf("config: vocab %d, ctx %d, emb %d, heads %d, layers %d, hidden %d, Wo %s\n",
           cfg.vocab_size, cfg.ctx_len, cfg.emb_dim, cfg.n_heads, cfg.n_layers,
           cfg.hidden_dim, cfg.use_wo ? "yes" : "no");
    printf("  wte      %10lld\n", V * C);
    printf("  wpe      %10lld\n", T * C);
    printf("  per block%10lld  (MHA %lld + FFN %lld + 4 norms %lld)\n",
           per_block, mha, ffn, 4 * C);
    printf("  blocks   %10lld  (%d x %lld)\n", per_block * cfg.n_layers, cfg.n_layers, per_block);
    printf("  lnf      %10lld\n", 2 * C);
    printf("  wout     %10lld\n", C * V);
    printf("  total    %10lld  (%.2f MB of float32)\n",
           gpt_config_num_params(&cfg),
           (double)gpt_config_num_params(&cfg) * 4.0 / (1024.0 * 1024.0));
    return 0;
}

/* ======================================================================= */
/*  main                                                                   */
/* ======================================================================= */


/* ======================================================================= */
/*  attncheck: isolate the causal multi-head attention kernels             */
/* ======================================================================= */

static int cmd_attncheck(int argc, char **argv) {
    const int B  = arg_int(argc, argv, "--batch", 2);
    const int T  = arg_int(argc, argv, "--ctx", 4);
    const int H  = arg_int(argc, argv, "--heads", 2);
    const int DH = arg_int(argc, argv, "--dhead", 4);
    const int C  = H * DH;

    rng_seed(7);
    const size_t n_qkv = (size_t)B * T * 3 * C;
    const size_t n_out = (size_t)B * T * C;
    const size_t n_att = (size_t)B * H * T * T;

    float *qkv   = (float *)malloc(sizeof(float) * n_qkv);
    float *out   = (float *)malloc(sizeof(float) * n_out);
    float *dattn = (float *)malloc(sizeof(float) * n_out);
    float *att   = (float *)malloc(sizeof(float) * n_att);
    float *dqkv  = (float *)malloc(sizeof(float) * n_qkv);

    for (size_t i = 0; i < n_qkv; i++) qkv[i]   = rng_uniform(-0.5f, 0.5f);
    for (size_t i = 0; i < n_out; i++) dattn[i] = rng_uniform(-0.5f, 0.5f);

    const float scale = 1.0f / sqrtf((float)DH);

    attn_forward_ref(out, att, qkv, B, T, C, H, scale);
    attn_backward_ref(dqkv, dattn, att, qkv, B, T, C, H, scale);

    double l0 = 0.0;
    for (size_t i = 0; i < n_out; i++) l0 += (double)out[i] * dattn[i];
    printf("attncheck B=%d T=%d H=%d DH=%d  loss=%.8f\n", B, T, H, DH, l0);

    const float h = 1e-3f;
    int failed = 0;
    for (int k = 0; k < 40; k++) {
        const int i = rng_int((int)n_qkv);
        const float orig = qkv[i];
        const float ana  = dqkv[i];

        qkv[i] = orig + h;
        attn_forward_ref(out, att, qkv, B, T, C, H, scale);
        double l1 = 0.0;
        for (size_t j = 0; j < n_out; j++) l1 += (double)out[j] * dattn[j];

        qkv[i] = orig - h;
        attn_forward_ref(out, att, qkv, B, T, C, H, scale);
        double l2 = 0.0;
        for (size_t j = 0; j < n_out; j++) l2 += (double)out[j] * dattn[j];

        qkv[i] = orig;

        const float num = (float)((l1 - l2) / (2.0 * (double)h));
        float denom = fabsf(ana) + fabsf(num);
        if (denom < 1e-8f) denom = 1e-8f;
        const float rel = fabsf(ana - num) / denom;
        if (rel > 0.02f) failed++;
        if (rel > 0.02f || arg_flag(argc, argv, "--verbose"))
            printf("  qkv[%5d] ana %+9.5f num %+9.5f rel %.4f%s\n",
                   i, ana, num, rel, rel > 0.02f ? "  <-- FAIL" : "");
    }
    printf("attncheck: 40 probes, %d failed\n", failed);

    free(qkv); free(out); free(dattn); free(att); free(dqkv);
    return failed == 0 ? 0 : 1;
}


/* ======================================================================= */
/*  lncheck: isolate LayerNorm forward/backward                            */
/* ======================================================================= */

static double ln_loss(const float *x, const float *g, const float *b,
                      const float *dout, int rows, int C,
                      float *out, float *mean, float *rstd) {
    layernorm_forward(out, mean, rstd, x, g, b, rows, C, 1e-5f);
    double l = 0.0;
    for (int i = 0; i < rows * C; i++) l += (double)out[i] * dout[i];
    return l;
}

static int cmd_lncheck(int argc, char **argv) {
    const int rows = arg_int(argc, argv, "--batch", 8);
    const int C    = arg_int(argc, argv, "--emb", 8);
    rng_seed(3);

    float *x    = (float *)malloc(sizeof(float) * rows * C);
    float *g    = (float *)malloc(sizeof(float) * C);
    float *b    = (float *)malloc(sizeof(float) * C);
    float *out  = (float *)malloc(sizeof(float) * rows * C);
    float *mean = (float *)malloc(sizeof(float) * rows);
    float *rstd = (float *)malloc(sizeof(float) * rows);
    float *dout = (float *)malloc(sizeof(float) * rows * C);
    float *dx   = (float *)malloc(sizeof(float) * rows * C);
    float *dg   = (float *)calloc((size_t)C, sizeof(float));
    float *db   = (float *)calloc((size_t)C, sizeof(float));

    for (int i = 0; i < rows * C; i++) { x[i] = rng_normal(); dout[i] = rng_normal(); }
    for (int j = 0; j < C; j++) { g[j] = rng_normal(); b[j] = rng_normal(); }

    layernorm_forward(out, mean, rstd, x, g, b, rows, C, 1e-5f);
    layernorm_backward(dx, dg, db, dout, x, g, mean, rstd, rows, C);

    const float h = 1e-3f;
    int failed = 0;

    for (int k = 0; k < 12; k++) {
        const int i = rng_int(rows * C);
        const float orig = x[i];
        const float ana = dx[i];
        x[i] = orig + h; double l1 = ln_loss(x, g, b, dout, rows, C, out, mean, rstd);
        x[i] = orig - h; double l2 = ln_loss(x, g, b, dout, rows, C, out, mean, rstd);
        x[i] = orig;
        const float num = (float)((l1 - l2) / (2.0 * h));
        float den = fabsf(ana) + fabsf(num); if (den < 1e-8f) den = 1e-8f;
        const float rel = fabsf(ana - num) / den;
        if (rel > 0.02f) failed++;
        printf("  x[%3d] ana %+9.5f num %+9.5f rel %.4f%s\n", i, ana, num, rel, rel > 0.02f ? " FAIL" : "");
    }
    for (int k = 0; k < 6; k++) {
        const int j = rng_int(C);
        const float orig = g[j];
        const float ana = dg[j];
        g[j] = orig + h; double l1 = ln_loss(x, g, b, dout, rows, C, out, mean, rstd);
        g[j] = orig - h; double l2 = ln_loss(x, g, b, dout, rows, C, out, mean, rstd);
        g[j] = orig;
        const float num = (float)((l1 - l2) / (2.0 * h));
        float den = fabsf(ana) + fabsf(num); if (den < 1e-8f) den = 1e-8f;
        const float rel = fabsf(ana - num) / den;
        if (rel > 0.02f) failed++;
        printf("  g[%3d] ana %+9.5f num %+9.5f rel %.4f%s\n", j, ana, num, rel, rel > 0.02f ? " FAIL" : "");
    }
    for (int k = 0; k < 6; k++) {
        const int j = rng_int(C);
        const float orig = b[j];
        const float ana = db[j];
        b[j] = orig + h; double l1 = ln_loss(x, g, b, dout, rows, C, out, mean, rstd);
        b[j] = orig - h; double l2 = ln_loss(x, g, b, dout, rows, C, out, mean, rstd);
        b[j] = orig;
        const float num = (float)((l1 - l2) / (2.0 * h));
        float den = fabsf(ana) + fabsf(num); if (den < 1e-8f) den = 1e-8f;
        const float rel = fabsf(ana - num) / den;
        if (rel > 0.02f) failed++;
        printf("  b[%3d] ana %+9.5f num %+9.5f rel %.4f%s\n", j, ana, num, rel, rel > 0.02f ? " FAIL" : "");
    }

    printf("lncheck: 24 probes, %d failed\n", failed);
    free(x); free(g); free(b); free(out); free(mean); free(rstd);
    free(dout); free(dx); free(dg); free(db);
    return failed == 0 ? 0 : 1;
}

static void usage(void) {
    printf(
        "llm-c -- a GPT in pure C, trained from scratch\n\n"
        "  llm bpe       --data <corpus.txt> --merges N --out <prefix>\n"
        "  llm train     --tokens <prefix.tokens.bin> --merges <prefix.merges.bin>\n"
        "                [--out checkpoints/ckpt.bin] [--batch 32] [--ctx 64]\n"
        "                [--emb 128] [--heads 8] [--layers 4] [--hidden 512]\n"
        "                [--steps 4000] [--lr 1e-3] [--min-lr 1e-4]\n"
        "                [--warmup 100] [--weight-decay 0.1] [--grad-clip 1.0]\n"
        "                [--dropout 0.0] [--val-frac 0.05] [--threads N]\n"
        "                [--eval-every 250] [--save-every 500] [--minutes M]\n"
        "                [--seed 1234] [--resume]\n"
        "  llm sample    --ckpt <file> --prompt \"ROMEO:\" [--tokens 200]\n"
        "                [--temp 0.8] [--top-k 40] [--seed N]\n"
        "  llm info      --ckpt <file> [--data <corpus.txt>]\n"
        "  llm params    [--vocab 2048] [--emb 128] [--layers 4] [--use-wo]\n"
        "  llm roundtrip --merges <f.merges.bin> --data <corpus.txt>\n"
        "  llm export    --ckpt <file> [--out weights.bin]\n"
        "  llm attncheck | lncheck\n"
        "  llm gradcheck [--layers L] [--heads H] [--emb C] [--ctx T] [--batch B]\n"
        "                [--use-wo] [--dropout P] [--hd H] [--verbose]\n");
}

int main(int argc, char **argv) {
    tensor_set_threads(0);   /* every hardware thread by default */
    if (argc < 2) { usage(); return 1; }

    if (strcmp(argv[1], "bpe") == 0)       return cmd_bpe(argc, argv);
    if (strcmp(argv[1], "train") == 0)     return cmd_train(argc, argv);
    if (strcmp(argv[1], "sample") == 0)    return cmd_sample(argc, argv);
    if (strcmp(argv[1], "info") == 0)      return cmd_info(argc, argv);
    if (strcmp(argv[1], "params") == 0)    return cmd_params(argc, argv);
    if (strcmp(argv[1], "roundtrip") == 0) return cmd_roundtrip(argc, argv);
    if (strcmp(argv[1], "export") == 0)    return cmd_export(argc, argv);
    if (strcmp(argv[1], "gradcheck") == 0) return cmd_gradcheck(argc, argv);
    if (strcmp(argv[1], "attncheck") == 0) return cmd_attncheck(argc, argv);
    if (strcmp(argv[1], "lncheck") == 0) return cmd_lncheck(argc, argv);

    usage();
    return 1;
}
