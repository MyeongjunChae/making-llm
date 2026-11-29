/* train.c -- the training loop: dataloader, AdamW, LR schedule, checkpoints. */
#include "model.h"
#include "tokenizer.h"
#include "cli.h"

#include <math.h>

#define PI_F 3.14159265358979323846f

typedef struct {
    float *m;
    float *v;
    int    t;
} AdamW;

/* ======================================================================= */
/*  small helpers                                                          */
/* ======================================================================= */

static int load_tokens(const char *path, int **out, int *n_out) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "train: cannot open %s\n", path); return -1; }
    fseek(f, 0, SEEK_END);
    const long bytes = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (bytes <= 0 || bytes % 4 != 0) {
        fprintf(stderr, "train: %s is not a raw int32 token file\n", path);
        fclose(f);
        return -1;
    }
    const int n = (int)(bytes / 4);
    int *buf = (int *)malloc((size_t)bytes);
    if (!buf) { fclose(f); return -1; }
    if (fread(buf, 1, (size_t)bytes, f) != (size_t)bytes) { free(buf); fclose(f); return -1; }
    fclose(f);
    *out = buf;
    *n_out = n;
    return 0;
}

static void shuffle_int(int *a, int n) {
    for (int i = n - 1; i > 0; i--) {
        const int j = rng_int(i + 1);
        const int t = a[i];
        a[i] = a[j];
        a[j] = t;
    }
}

static void fill_batch(Acts *a, const int *tokens, const int *starts, int B, int T) {
    for (int b = 0; b < B; b++) {
        const int s = starts[b];
        for (int t = 0; t < T; t++) {
            a->idx[(size_t)b * T + t]     = tokens[s + t];
            a->targets[(size_t)b * T + t] = tokens[s + t + 1];
        }
    }
}

static float grad_norm(GPT *g) {
    double s = 0.0;
    for (int i = 0; i < g->n_registry; i++) {
        const Param *p = g->registry[i];
        s += sum_squares_double(p->grad, p->size);
    }
    return (float)sqrt(s);
}

static void scale_grads(GPT *g, float scale) {
    for (int i = 0; i < g->n_registry; i++) {
        Param *p = g->registry[i];
        for (int j = 0; j < p->size; j++) p->grad[j] *= scale;
    }
}

static void adamw_init(AdamW *o, long long n) {
    o->m = (float *)calloc((size_t)n, sizeof(float));
    o->v = (float *)calloc((size_t)n, sizeof(float));
    o->t = 0;
    if (!o->m || !o->v) { fprintf(stderr, "fatal: oom for optimizer state\n"); exit(1); }
}

static void adamw_step(GPT *g, AdamW *o, float lr, float b1, float b2,
                       float eps, float wd) {
    o->t++;
    const float bc1 = 1.0f - powf(b1, (float)o->t);
    const float bc2 = 1.0f - powf(b2, (float)o->t);
    const float inv_bc1 = 1.0f / bc1;
    const float inv_bc2 = 1.0f / bc2;

    long long off = 0;
    for (int i = 0; i < g->n_registry; i++) {
        Param *p = g->registry[i];
        float *pm = o->m + off;
        float *pv = o->v + off;
        for (int j = 0; j < p->size; j++) {
            const float gr = p->grad[j];
            pm[j] = b1 * pm[j] + (1.0f - b1) * gr;
            pv[j] = b2 * pv[j] + (1.0f - b2) * gr * gr;
            const float mh = pm[j] * inv_bc1;
            const float vh = pv[j] * inv_bc2;
            float upd = lr * mh / (sqrtf(vh) + eps);
            if (p->decay) upd += lr * wd * p->data[j];
            p->data[j] -= upd;
        }
        off += p->size;
    }
}

static float lr_at(int step, int warmup, int total, float max_lr, float min_lr) {
    if (warmup > 0 && step < warmup) return max_lr * (float)(step + 1) / (float)warmup;
    int span = total - warmup;
    if (span <= 0) return max_lr;
    float p = (float)(step - warmup) / (float)span;
    if (p < 0.0f) p = 0.0f;
    if (p > 1.0f) p = 1.0f;
    const float c = 0.5f * (1.0f + cosf(PI_F * p));
    return min_lr + c * (max_lr - min_lr);
}

static float evaluate(GPT *g, Acts *a, const int *tok, int n_tok,
                      int B, int T, int max_batches) {
    const float old_rate = g->cfg.drop_rate;
    g->cfg.drop_rate = 0.0f;

    const int n_windows = (n_tok - 1 - T) / T + 1;
    int use = max_batches;
    if (use * B > n_windows) use = n_windows / B;
    if (use < 1) use = 1;

    double total = 0.0;
    for (int i = 0; i < use; i++) {
        for (int b = 0; b < B; b++) {
            const int s = (i * B + b) * T;
            if (s + T >= n_tok) break;
            for (int t = 0; t < T; t++) {
                a->idx[(size_t)b * T + t]     = tok[s + t];
                a->targets[(size_t)b * T + t] = tok[s + t + 1];
            }
        }
        total += (double)gpt_forward(g, a);
    }

    g->cfg.drop_rate = old_rate;
    return (float)(total / (double)use);
}

/* ======================================================================= */
/*  train                                                                  */
/* ======================================================================= */

int cmd_train(int argc, char **argv) {
    const char *tokens_path = arg_str(argc, argv, "--tokens", NULL);
    const char *merges_path = arg_str(argc, argv, "--merges", NULL);
    const char *out_path    = arg_str(argc, argv, "--out", "checkpoints/ckpt.bin");

    if (!tokens_path) {
        fprintf(stderr, "train: --tokens <file.tokens.bin> is required\n");
        return 1;
    }

    const int B     = arg_int(argc, argv, "--batch", 32);
    const int T     = arg_int(argc, argv, "--ctx", 64);
    const int emb   = arg_int(argc, argv, "--emb", 128);
    const int heads = arg_int(argc, argv, "--heads", 8);
    const int layers= arg_int(argc, argv, "--layers", 4);
    const int hidden= arg_int(argc, argv, "--hidden", 4 * 128);
    const int steps = arg_int(argc, argv, "--steps", 4000);
    const int warmup= arg_int(argc, argv, "--warmup", 100);
    const int eval_every = arg_int(argc, argv, "--eval-every", 250);
    const int eval_batches = arg_int(argc, argv, "--eval-batches", 20);
    const int save_every = arg_int(argc, argv, "--save-every", 500);
    const int log_every  = arg_int(argc, argv, "--log-every", 10);
    const int threads    = arg_int(argc, argv, "--threads", 0);
    const float lr       = arg_float(argc, argv, "--lr", 1e-3f);
    const float min_lr   = arg_float(argc, argv, "--min-lr", 1e-4f);
    const float wd       = arg_float(argc, argv, "--weight-decay", 0.1f);
    const float clip     = arg_float(argc, argv, "--grad-clip", 1.0f);
    const float beta1    = arg_float(argc, argv, "--beta1", 0.9f);
    const float beta2    = arg_float(argc, argv, "--beta2", 0.99f);
    const float eps      = arg_float(argc, argv, "--adam-eps", 1e-8f);
    const float val_frac = arg_float(argc, argv, "--val-frac", 0.05f);
    const float dropout  = arg_float(argc, argv, "--dropout", 0.0f);
    const float minutes  = arg_float(argc, argv, "--minutes", 0.0f);
    const int   seed     = arg_int(argc, argv, "--seed", 1234);
    const int   resume   = arg_flag(argc, argv, "--resume");
    const int   use_wo   = arg_flag(argc, argv, "--use-wo");

    rng_seed((unsigned int)seed);
    tensor_set_threads(threads);

    int *tokens = NULL;
    int n_tokens = 0;
    if (load_tokens(tokens_path, &tokens, &n_tokens) != 0) return 1;

    int n_train = (int)((double)n_tokens * (1.0 - (double)val_frac));
    if (n_train < T + 2) { fprintf(stderr, "train: corpus too small\n"); return 1; }
    const int *val_tokens = tokens + n_train;
    const int n_val = n_tokens - n_train;

    GPT gpt;
    Tokenizer tk;
    AdamW opt;
    memset(&gpt, 0, sizeof(gpt));
    memset(&tk, 0, sizeof(tk));
    memset(&opt, 0, sizeof(opt));

    long long step = 0;
    int resumed = 0;

    if (resume) {
        FILE *probe = fopen(out_path, "rb");
        if (probe) {
            fclose(probe);
            if (gpt_load(&gpt, &tk, out_path, &step, &opt.m, &opt.v) == 0) {
                opt.t = (int)step;
                resumed = 1;
                printf("resumed from %s at step %lld\n", out_path, step);
                fflush(stdout);
            }
        }
    }

    if (!resumed) {
        if (!merges_path) {
            fprintf(stderr, "train: --merges <file.merges.bin> is required unless resuming\n");
            return 1;
        }
        if (tokenizer_load(&tk, merges_path) != 0) return 1;

        GPTConfig cfg;
        gpt_config_default(&cfg);
        cfg.vocab_size = tk.vocab_size;
        cfg.ctx_len    = T;
        cfg.emb_dim    = emb;
        cfg.n_heads    = heads;
        cfg.n_layers   = layers;
        cfg.hidden_dim = hidden;
        cfg.drop_rate  = dropout;
        cfg.use_wo     = use_wo;

        if (emb % heads != 0) {
            fprintf(stderr, "train: --emb must be divisible by --heads\n");
            return 1;
        }
        gpt_init(&gpt, &cfg);
        adamw_init(&opt, gpt.n_params);
    }

    Acts *acts = acts_create(&gpt.cfg, B, T);

    const int cfg_T = gpt.cfg.ctx_len;
    if (cfg_T != T) {
        fprintf(stderr, "train: checkpoint ctx (%d) differs from --ctx (%d)\n", cfg_T, T);
        return 1;
    }

    const int n_windows = (n_train - 1 - T) / T + 1;
    if (n_windows < B) { fprintf(stderr, "train: not enough windows\n"); return 1; }

    int *starts = (int *)malloc(sizeof(int) * (size_t)n_windows);
    if (!starts) return 1;
    for (int i = 0; i < n_windows; i++) starts[i] = i * T;
    shuffle_int(starts, n_windows);

    printf("=== llm-c training ===\n");
    printf("params          : %lld\n", gpt.n_params);
    printf("vocab / ctx     : %d / %d\n", gpt.cfg.vocab_size, T);
    printf("attention Wo    : %s\n", gpt.cfg.use_wo ? "yes (GPT-2)" : "no (article)");
    printf("emb / heads / L : %d / %d / %d\n", gpt.cfg.emb_dim, gpt.cfg.n_heads, gpt.cfg.n_layers);
    printf("tokens train/val: %d / %d\n", n_train, n_val);
    printf("windows / batch : %d / %d  (%d tokens per step)\n", n_windows, B, B * T);
    printf("steps           : %d\n", steps);
    printf("threads         : %d\n", tensor_get_threads());
    fflush(stdout);

    double t0 = now_seconds();
    double tokens_done = 0.0;
    int pos = 0;
    float best_val = 1e30f;

    int s = (int)step;
    for (; s < steps; s++) {
        if (minutes > 0.0f && (now_seconds() - t0) / 60.0 > (double)minutes) {
            printf("time budget reached at step %d\n", s);
            break;
        }

        if (pos + B > n_windows) {
            shuffle_int(starts, n_windows);
            pos = 0;
        }

        fill_batch(acts, tokens, starts + pos, B, T);
        pos += B;

        gpt_zero_grad(&gpt);
        const float loss = gpt_forward(&gpt, acts);
        gpt_backward(&gpt, acts);

        const float gn = grad_norm(&gpt);
        if (clip > 0.0f && gn > clip) scale_grads(&gpt, clip / gn);

        const float cur_lr = lr_at(s, warmup, steps, lr, min_lr);
        adamw_step(&gpt, &opt, cur_lr, beta1, beta2, eps, wd);

        tokens_done += (double)B * T;

        if (s % log_every == 0) {
            const double el = now_seconds() - t0;
            printf("step %5d | loss %7.4f | lr %.2e | gnorm %7.3f | %.0f tok/s | %.1fs\n",
                   s, loss, cur_lr, gn, tokens_done / (el > 1e-9 ? el : 1.0), el);
            fflush(stdout);
        }

        if (eval_every > 0 && (s + 1) % eval_every == 0) {
            const float vl = evaluate(&gpt, acts, val_tokens, n_val, B, T, eval_batches);
            printf("  eval step %5d | val loss %7.4f | ppl %8.2f%s\n",
                   s + 1, vl, expf(vl), vl < best_val ? "  *best*" : "");
            fflush(stdout);

            if (vl < best_val) {
                best_val = vl;
                char best_path[1024];
                snprintf(best_path, sizeof(best_path), "%s.best", out_path);
                gpt_save(&gpt, &tk, best_path, s + 1, opt.m, opt.v);
            }
        }

        if (save_every > 0 && (s + 1) % save_every == 0) {
            gpt_save(&gpt, &tk, out_path, s + 1, opt.m, opt.v);
            printf("  saved %s at step %d\n", out_path, s + 1);
            fflush(stdout);
        }
    }

    gpt_save(&gpt, &tk, out_path, s, opt.m, opt.v);
    printf("done: %d steps, final checkpoint %s\n", s, out_path);

    free(starts);
    free(tokens);
    acts_free(acts);
    free(opt.m);
    free(opt.v);
    gpt_free(&gpt);
    tokenizer_free(&tk);
    return 0;
}
