/* sample.c -- autoregressive generation (greedy / temperature / top-k). */
#include "model.h"
#include "tokenizer.h"
#include "cli.h"

#include <math.h>

static int sample_token(float *logits, int V, float temp, int topk) {
    if (temp <= 0.0f) {
        int best = 0;
        for (int i = 1; i < V; i++) if (logits[i] > logits[best]) best = i;
        return best;
    }

    for (int i = 0; i < V; i++) logits[i] /= temp;

    if (topk > 0 && topk < V) {
        float *tmp = (float *)malloc(sizeof(float) * (size_t)V);
        memcpy(tmp, logits, sizeof(float) * (size_t)V);
        float thr = -1e30f;
        for (int i = 0; i < topk; i++) {
            int best = -1;
            for (int j = 0; j < V; j++) if (tmp[j] > -1e29f && (best < 0 || tmp[j] > tmp[best])) best = j;
            if (best < 0) break;
            thr = tmp[best];
            tmp[best] = -1e30f;
        }
        free(tmp);
        for (int i = 0; i < V; i++) if (logits[i] < thr) logits[i] = -1e30f;
    }

    float mx = -1e30f;
    for (int i = 0; i < V; i++) if (logits[i] > mx) mx = logits[i];

    double sum = 0.0;
    for (int i = 0; i < V; i++) {
        if (logits[i] <= -1e29f) { logits[i] = 0.0f; continue; }
        logits[i] = expf(logits[i] - mx);
        sum += (double)logits[i];
    }

    float r = rng_uniform(0.0f, 1.0f) * (float)sum;
    float acc = 0.0f;
    for (int i = 0; i < V; i++) {
        acc += logits[i];
        if (acc >= r) return i;
    }
    return V - 1;
}

int cmd_sample(int argc, char **argv) {
    const char *ckpt   = arg_str(argc, argv, "--ckpt", "checkpoints/ckpt.bin");
    const char *prompt = arg_str(argc, argv, "--prompt", "\n");
    const int   n_new  = arg_int(argc, argv, "--tokens", 200);
    const float temp   = arg_float(argc, argv, "--temp", 0.8f);
    const int   topk   = arg_int(argc, argv, "--top-k", 40);
    const int   seed   = arg_int(argc, argv, "--seed", -1);
    const int   threads= arg_int(argc, argv, "--threads", 0);

    tensor_set_threads(threads);
    rng_seed(seed >= 0 ? (unsigned int)seed : 1234u);

    GPT gpt;
    Tokenizer tk;
    long long step = 0;
    if (gpt_load(&gpt, &tk, ckpt, &step, NULL, NULL) != 0) return 1;

    printf("loaded %s (step %lld, %lld params)\n", ckpt, step, gpt.n_params);

    int n_prompt = 0;
    int *ids = tokenizer_encode_alloc(&tk, (const unsigned char *)prompt,
                                      strlen(prompt), &n_prompt);
    if (!ids || n_prompt <= 0) {
        fprintf(stderr, "sample: empty prompt\n");
        return 1;
    }

    const int ctx = gpt.cfg.ctx_len;
    int *seq = (int *)malloc(sizeof(int) * (size_t)(n_prompt + n_new + 1));
    if (!seq) return 1;
    memcpy(seq, ids, sizeof(int) * (size_t)n_prompt);
    free(ids);
    int seq_len = n_prompt;

    Acts *a = acts_create(&gpt.cfg, 1, ctx);
    int *saved_targets = a->targets;
    a->targets = NULL;               /* generation needs no loss */

    for (int i = 0; i < n_new; i++) {
        const int start = seq_len > ctx ? seq_len - ctx : 0;
        const int len = seq_len - start;

        a->T = len;
        for (int t = 0; t < len; t++) a->idx[t] = seq[start + t];

        gpt_forward(&gpt, a);

        float *last = a->logits + (size_t)(len - 1) * (size_t)gpt.cfg.vocab_size;
        seq[seq_len++] = sample_token(last, gpt.cfg.vocab_size, temp, topk);
    }

    int out_n = 0;
    unsigned char *text = tokenizer_decode_alloc(&tk, seq, seq_len, &out_n);
    if (!text) { fprintf(stderr, "sample: decode failed\n"); return 1; }

    fwrite(text, 1, (size_t)out_n, stdout);
    printf("\n");

    free(text);
    free(seq);
    a->targets = saved_targets;
    acts_free(a);
    gpt_free(&gpt);
    tokenizer_free(&tk);
    return 0;
}
