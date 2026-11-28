#include "tokenizer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ======================================================================= */
/*  pair counting hash table                                               */
/* ======================================================================= */

typedef struct {
    unsigned int key;   /* (p0 << 16) | p1 */
    int          count;
    int          gen;   /* generation stamp: avoids clearing the table */
} PairSlot;

static unsigned int next_pow2(unsigned int v) {
    unsigned int p = 1024;
    while (p < v) p <<= 1;
    return p;
}

/* ======================================================================= */
/*  training                                                               */
/* ======================================================================= */

int bpe_train(const unsigned char *text, size_t n, int num_merges,
              Tokenizer *tk, int **tokens_out, int *num_tokens_out) {
    memset(tk, 0, sizeof(*tk));

    if (num_merges < 0) num_merges = 0;
    if (256 + num_merges > 65535) {
        fprintf(stderr, "bpe_train: vocabulary too large (max 65535)\n");
        return -1;
    }

    tk->merge_p0 = (unsigned int *)malloc(sizeof(unsigned int) * (size_t)(num_merges ? num_merges : 1));
    tk->merge_p1 = (unsigned int *)malloc(sizeof(unsigned int) * (size_t)(num_merges ? num_merges : 1));
    if (!tk->merge_p0 || !tk->merge_p1) return -1;

    int *tok = (int *)malloc(sizeof(int) * n);
    int *tmp = (int *)malloc(sizeof(int) * n);
    if (!tok || !tmp) { free(tok); free(tmp); return -1; }

    int len = (int)n;
    for (size_t i = 0; i < n; i++) tok[i] = (int)text[i];

    const unsigned int slots = next_pow2((unsigned int)(n > 1024 ? n : 1024));
    const unsigned int mask  = slots - 1;
    PairSlot *tab = (PairSlot *)calloc(slots, sizeof(PairSlot));
    if (!tab) { free(tok); free(tmp); return -1; }

    int m = 0;
    for (; m < num_merges; m++) {
        const int gen = m + 1;
        unsigned int best_key   = 0;
        int          best_count = 0;

        for (int i = 0; i + 1 < len; i++) {
            const unsigned int key =
                ((unsigned int)tok[i] << 16) | (unsigned int)tok[i + 1];

            unsigned int h = key * 2654435761u;
            h ^= h >> 15;
            unsigned int idx = h & mask;
            while (tab[idx].gen == gen && tab[idx].key != key) idx = (idx + 1) & mask;

            /* A slot that still belongs to an older generation is empty as
             * far as this merge is concerned, so its stale count has to be
             * reset before we start counting again. */
            if (tab[idx].gen != gen) {
                tab[idx].gen   = gen;
                tab[idx].key   = key;
                tab[idx].count = 0;
            }
            const int c = ++tab[idx].count;

            if (c > best_count || (c == best_count && key < best_key)) {
                best_count = c;
                best_key   = key;
            }
        }

        /* A pair has to appear at least twice to be worth a merge. */
        if (best_count < 2) break;

        const unsigned int p0 = best_key >> 16;
        const unsigned int p1 = best_key & 0xFFFFu;
        const int new_id = 256 + m;

        tk->merge_p0[m] = p0;
        tk->merge_p1[m] = p1;

        int new_len = 0;
        for (int i = 0; i < len;) {
            if (i + 1 < len && (unsigned int)tok[i] == p0 && (unsigned int)tok[i + 1] == p1) {
                tmp[new_len++] = new_id;
                i += 2;
            } else {
                tmp[new_len++] = tok[i];
                i += 1;
            }
        }

        int *swap = tok;
        tok = tmp;
        tmp = swap;
        len = new_len;
    }

    free(tab);
    free(tmp);

    tk->num_merges = m;
    tk->vocab_size = 256 + m;
    tokenizer_build(tk);

    if (tokens_out)     *tokens_out = tok;
    else                free(tok);
    if (num_tokens_out) *num_tokens_out = len;

    return 0;
}

/* ======================================================================= */
/*  build derived tables                                                   */
/* ======================================================================= */

void tokenizer_build(Tokenizer *tk) {
    const int V = tk->vocab_size;

    tk->bytes = (unsigned char **)calloc((size_t)V, sizeof(unsigned char *));
    tk->len   = (int *)calloc((size_t)V, sizeof(int));

    for (int i = 0; i < 256 && i < V; i++) {
        tk->bytes[i] = (unsigned char *)malloc(1);
        tk->bytes[i][0] = (unsigned char)i;
        tk->len[i] = 1;
    }

    for (int m = 0; m < tk->num_merges; m++) {
        const int id = 256 + m;
        const unsigned int p0 = tk->merge_p0[m];
        const unsigned int p1 = tk->merge_p1[m];
        const int l0 = tk->len[p0];
        const int l1 = tk->len[p1];
        tk->bytes[id] = (unsigned char *)malloc((size_t)(l0 + l1));
        memcpy(tk->bytes[id],     tk->bytes[p0], (size_t)l0);
        memcpy(tk->bytes[id] + l0, tk->bytes[p1], (size_t)l1);
        tk->len[id] = l0 + l1;
    }

    tk->rank = (short *)malloc(sizeof(short) * (size_t)V * (size_t)V);
    if (!tk->rank) { fprintf(stderr, "fatal: oom building rank table\n"); exit(1); }
    memset(tk->rank, 0xFF, sizeof(short) * (size_t)V * (size_t)V);   /* -1 */

    for (int m = 0; m < tk->num_merges; m++) {
        const unsigned int p0 = tk->merge_p0[m];
        const unsigned int p1 = tk->merge_p1[m];
        tk->rank[(size_t)p0 * V + p1] = (short)m;
    }
}

/* ======================================================================= */
/*  encode / decode                                                        */
/* ======================================================================= */

int tokenizer_encode(const Tokenizer *tk, const unsigned char *text, size_t n,
                     int *out, int out_cap) {
    if ((int)n > out_cap) return -1;

    const int V = tk->vocab_size;
    int *cur = (int *)malloc(sizeof(int) * (n ? n : 1));
    int *nxt = (int *)malloc(sizeof(int) * (n ? n : 1));
    if (!cur || !nxt) { free(cur); free(nxt); return -1; }

    int len = (int)n;
    for (size_t i = 0; i < n; i++) cur[i] = (int)text[i];

    while (len >= 2) {
        int best_rank = -1;
        int best_i    = -1;

        for (int i = 0; i + 1 < len; i++) {
            const int r = tk->rank[(size_t)cur[i] * V + cur[i + 1]];
            if (r >= 0 && (best_rank < 0 || r < best_rank)) {
                best_rank = r;
                best_i    = i;
            }
        }
        if (best_i < 0) break;

        const int p0 = (int)tk->merge_p0[best_rank];
        const int p1 = (int)tk->merge_p1[best_rank];
        const int new_id = 256 + best_rank;

        int new_len = 0;
        for (int i = 0; i < len;) {
            if (i + 1 < len && cur[i] == p0 && cur[i + 1] == p1) {
                nxt[new_len++] = new_id;
                i += 2;
            } else {
                nxt[new_len++] = cur[i];
                i += 1;
            }
        }

        int *swap = cur;
        cur = nxt;
        nxt = swap;
        len = new_len;
    }

    if (len > out_cap) { free(cur); free(nxt); return -1; }
    memcpy(out, cur, sizeof(int) * (size_t)len);

    free(cur);
    free(nxt);
    return len;
}

int tokenizer_decode(const Tokenizer *tk, const int *ids, int n,
                     unsigned char *out, int out_cap) {
    int total = 0;
    for (int i = 0; i < n; i++) total += tk->len[ids[i]];
    if (total + 1 > out_cap) return -1;

    int pos = 0;
    for (int i = 0; i < n; i++) {
        memcpy(out + pos, tk->bytes[ids[i]], (size_t)tk->len[ids[i]]);
        pos += tk->len[ids[i]];
    }
    out[pos] = '\0';
    return pos;
}

int *tokenizer_encode_alloc(const Tokenizer *tk, const unsigned char *text,
                            size_t n, int *out_n) {
    int cap = (int)n + 16;
    int *out = (int *)malloc(sizeof(int) * (size_t)cap);
    if (!out) return NULL;
    const int got = tokenizer_encode(tk, text, n, out, cap);
    if (got < 0) { free(out); return NULL; }
    if (out_n) *out_n = got;
    return out;
}

unsigned char *tokenizer_decode_alloc(const Tokenizer *tk, const int *ids,
                                      int n, int *out_n) {
    int cap = 1;
    for (int i = 0; i < n; i++) cap += tk->len[ids[i]];
    unsigned char *out = (unsigned char *)malloc((size_t)cap);
    if (!out) return NULL;
    const int got = tokenizer_decode(tk, ids, n, out, cap);
    if (got < 0) { free(out); return NULL; }
    if (out_n) *out_n = got;
    return out;
}

/* ======================================================================= */
/*  serialization                                                          */
/* ======================================================================= */

int tokenizer_save(const Tokenizer *tk, const char *path) {
    FILE *f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "tokenizer_save: cannot open %s\n", path); return -1; }

    fwrite("BPE1", 1, 4, f);
    fwrite(&tk->vocab_size, sizeof(int), 1, f);
    fwrite(&tk->num_merges, sizeof(int), 1, f);
    for (int m = 0; m < tk->num_merges; m++) {
        const unsigned int pair[2] = { tk->merge_p0[m], tk->merge_p1[m] };
        fwrite(pair, sizeof(unsigned int), 2, f);
    }
    fclose(f);
    return 0;
}

int tokenizer_load(Tokenizer *tk, const char *path) {
    memset(tk, 0, sizeof(*tk));

    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "tokenizer_load: cannot open %s\n", path); return -1; }

    char magic[4];
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "BPE1", 4) != 0) {
        fprintf(stderr, "tokenizer_load: %s is not a BPE1 file\n", path);
        fclose(f);
        return -1;
    }
    if (fread(&tk->vocab_size, sizeof(int), 1, f) != 1 ||
        fread(&tk->num_merges, sizeof(int), 1, f) != 1) {
        fclose(f);
        return -1;
    }

    tk->merge_p0 = (unsigned int *)malloc(sizeof(unsigned int) * (size_t)(tk->num_merges ? tk->num_merges : 1));
    tk->merge_p1 = (unsigned int *)malloc(sizeof(unsigned int) * (size_t)(tk->num_merges ? tk->num_merges : 1));
    if (!tk->merge_p0 || !tk->merge_p1) { fclose(f); return -1; }

    for (int m = 0; m < tk->num_merges; m++) {
        unsigned int pair[2];
        if (fread(pair, sizeof(unsigned int), 2, f) != 2) { fclose(f); return -1; }
        tk->merge_p0[m] = pair[0];
        tk->merge_p1[m] = pair[1];
    }
    fclose(f);

    tokenizer_build(tk);
    return 0;
}

void tokenizer_free(Tokenizer *tk) {
    if (tk->bytes) {
        for (int i = 0; i < tk->vocab_size; i++) free(tk->bytes[i]);
        free(tk->bytes);
    }
    free(tk->len);
    free(tk->merge_p0);
    free(tk->merge_p1);
    free(tk->rank);
    memset(tk, 0, sizeof(*tk));
}
