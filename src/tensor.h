/* tensor.h -- flat-array tensor primitives and the numeric kernels.
 *
 * Everything the model does is: multiply a matrix by another matrix, add a
 * vector, normalize a row, and exponentiate. There is no autograd here; every
 * kernel has an explicit forward and backward counterpart.
 *
 * A "tensor" is, as the article says, one flat strip of floats in RAM plus
 * some integers describing how to read it.  We keep that idea in `Param`
 * (data + shape metadata) and pass the dimensions explicitly to the kernels,
 * because a kernel is just a triple loop and the shape is not needed inside.
 */
#ifndef TENSOR_H
#define TENSOR_H

#include <stddef.h>

typedef struct {
    char   name[48];
    float *data;
    float *grad;
    int    size;       /* total number of floats                */
    int    ndim;
    int    shape[4];   /* row-major, shape[0] is the outer dim  */
    int    decay;      /* 1 = weight decay applies (AdamW)      */
} Param;

/* ---- lifetime ---------------------------------------------------------- */
void  param_alloc(Param *p, const char *name, int ndim, const int *shape, int decay);
void  param_free(Param *p);
void  param_zero_grad(Param *p);
void  param_init_normal(Param *p, float std);
void  param_init_ones(Param *p);
void  param_init_zeros(Param *p);

/* ---- random numbers ---------------------------------------------------- */
void  rng_seed(unsigned int seed);
float rng_uniform(float lo, float hi);
float rng_normal(void);
int   rng_int(int n);              /* [0, n) */

/* ---- threads ----------------------------------------------------------- */
void  tensor_set_threads(int n);
int   tensor_get_threads(void);

/* ---- kernels ----------------------------------------------------------- */
/* out[rows,cout] = x[rows,cin] @ w[cin,cout] + b[cout]      (b may be NULL) */
void matmul_forward(float *out, const float *x, const float *w, const float *b,
                    int rows, int cin, int cout);

/* Accumulates into dx / dw / db.  Any of the three may be NULL.
 * dx and db are overwritten; dw is accumulated (caller zeroes it once). */
void matmul_backward(float *dx, float *dw, float *db,
                     const float *dout, const float *x, const float *w,
                     int rows, int cin, int cout);

/* Row-wise LayerNorm over the last axis. */
void layernorm_forward(float *out, float *mean_out, float *rstd_out,
                       const float *x, const float *g, const float *b,
                       int rows, int C, float eps);
void layernorm_backward(float *dx, float *dg, float *db,
                        const float *dout, const float *x, const float *g,
                        const float *mean, const float *rstd,
                        int rows, int C);

/* GELU, tanh approximation. */
void gelu_forward(float *out, const float *x, int n);
void gelu_backward(float *dx, const float *dout, const float *x, int n);

/* out = a + b  /  da = db = dout */
void add_forward(float *out, const float *a, const float *b, int n);
void add_backward(float *da, float *db, const float *dout, int n);

/* In-place row-wise softmax. `rows` rows of length `n`. */
void softmax_rows(float *x, int rows, int n);

/* Fused softmax + negative log likelihood.
 * Writes dlogits (already divided by rows) and returns the mean loss. */
float crossentropy_forward(float *dlogits, const float *logits,
                           const int *targets, int rows, int V);

/* ---- small utilities --------------------------------------------------- */
float  sum_floats(const float *x, int n);
double sum_squares_double(const float *x, int n);
void   transpose_into(float *dst, const float *src, int rows, int cols);

#endif /* TENSOR_H */
