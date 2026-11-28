/* tokenizer.h -- byte-level BPE, trained from scratch.
 *
 * Base vocabulary is the 256 byte values, so any file can be encoded and the
 * encode -> decode round trip is exact.  Merges are learned in order; a merge
 * id is 256 + its rank, so vocab_size == 256 + num_merges.
 */
#ifndef TOKENIZER_H
#define TOKENIZER_H

#include <stddef.h>

typedef struct {
    int            vocab_size;
    int            num_merges;
    unsigned int  *merge_p0;   /* [num_merges] */
    unsigned int  *merge_p1;   /* [num_merges] */
    unsigned char **bytes;     /* [vocab_size] byte expansion of each id */
    int           *len;        /* [vocab_size] length of that expansion  */
    short         *rank;       /* [vocab_size*vocab_size] merge rank or -1 */
} Tokenizer;

/* Learn `num_merges` merges from `text`.  On return `tk` is fully built and
 * `*tokens_out` holds the encoded corpus (malloc'ed, caller frees). */
int  bpe_train(const unsigned char *text, size_t n, int num_merges,
               Tokenizer *tk, int **tokens_out, int *num_tokens_out);

/* Rebuild bytes/len/rank from an already-populated merge table. */
void tokenizer_build(Tokenizer *tk);

/* Encode / decode.  Return the number of ids (or bytes) written, or -1 if
 * the output buffer is too small. */
int  tokenizer_encode(const Tokenizer *tk, const unsigned char *text, size_t n,
                      int *out, int out_cap);
int  tokenizer_decode(const Tokenizer *tk, const int *ids, int n,
                      unsigned char *out, int out_cap);

/* Convenience wrappers that allocate the result. */
int *tokenizer_encode_alloc(const Tokenizer *tk, const unsigned char *text,
                            size_t n, int *out_n);
unsigned char *tokenizer_decode_alloc(const Tokenizer *tk, const int *ids,
                                      int n, int *out_n);

int  tokenizer_save(const Tokenizer *tk, const char *path);
int  tokenizer_load(Tokenizer *tk, const char *path);
void tokenizer_free(Tokenizer *tk);

#endif /* TOKENIZER_H */
