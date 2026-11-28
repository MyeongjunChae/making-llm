#include "tensor.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#define PI_F            3.14159265358979323846f
#define SQRT_2_OVER_PI  0.7978845608028654f
#define GELU_C          0.044715f

/* ======================================================================= */
/*  random numbers: xorshift32 + Box-Muller                                */
/* ======================================================================= */

static unsigned int g_rng_state = 0x9E3779B9u;

void rng_seed(unsigned int seed) { g_rng_state = seed ? seed : 1u; }

static unsigned int xorshift32(void) {
    unsigned int x = g_rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng_state = x;
    return x;
}

/* [0, 1) with 24 bits of resolution */
float rng_uniform(float lo, float hi) {
    float u = (float)(xorshift32() >> 8) * (1.0f / 16777216.0f);
    return lo + u * (hi - lo);
}

float rng_normal(void) {
    /* Box-Muller. Guard u1 against log(0). */
    float u1 = rng_uniform(0.0f, 1.0f);
    float u2 = rng_uniform(0.0f, 1.0f);
    if (u1 < 1e-7f) u1 = 1e-7f;
    return sqrtf(-2.0f * logf(u1)) * cosf(2.0f * PI_F * u2);
}

int rng_int(int n) { return (int)(xorshift32() % (unsigned int)n); }

/* ======================================================================= */
/*  threading                                                              */
/* ======================================================================= */

static int g_threads = 1;

void tensor_set_threads(int n) {
#ifdef _OPENMP
    /* 0 (or negative) means "use every hardware thread we are allowed". */
    if (n < 1) n = omp_get_max_threads();
    g_threads = n;
    omp_set_num_threads(n);
#else
    if (n < 1) n = 1;
    g_threads = n;
#endif
}

int tensor_get_threads(void) { return g_threads; }

/* ======================================================================= */
/*  Param                                                                  */
/* ======================================================================= */

void param_alloc(Param *p, const char *name, int ndim, const int *shape, int decay) {
    int size = 1;
    memset(p, 0, sizeof(*p));
    snprintf(p->name, sizeof(p->name), "%s", name);
    p->ndim  = ndim;
    for (int i = 0; i < ndim; i++) {
        p->shape[i] = shape[i];
        size *= shape[i];
    }
    p->size  = size;
    p->decay = decay;
    p->data  = (float *)calloc((size_t)size, sizeof(float));
    p->grad  = (float *)calloc((size_t)size, sizeof(float));
    if (!p->data || !p->grad) {
        fprintf(stderr, "fatal: out of memory allocating %s (%d floats)\n", name, size);
        exit(1);
    }
}

void param_free(Param *p) {
    free(p->data);
    free(p->grad);
    p->data = p->grad = NULL;
    p->size = 0;
}

void param_zero_grad(Param *p) {
    if (p->grad) memset(p->grad, 0, sizeof(float) * (size_t)p->size);
}

void param_init_normal(Param *p, float std) {
    for (int i = 0; i < p->size; i++) p->data[i] = rng_normal() * std;
}

void param_init_ones(Param *p) {
    for (int i = 0; i < p->size; i++) p->data[i] = 1.0f;
}

void param_init_zeros(Param *p) {
    for (int i = 0; i < p->size; i++) p->data[i] = 0.0f;
}

/* ======================================================================= */
/*  matrix multiply                                                        */
/* ======================================================================= */

void matmul_forward(float *out, const float *x, const float *w, const float *b,
                    int rows, int cin, int cout) {
    /* For each row we walk the rows of w and accumulate a whole output row.
     * The inner loop runs over contiguous memory in both operands, which is
     * what lets the compiler vectorize it. */
    int i;
#pragma omp parallel for schedule(static) if (rows > 8)
    for (i = 0; i < rows; i++) {
        float       *o  = out + (size_t)i * cout;
        const float *xi = x   + (size_t)i * cin;

        if (b) memcpy(o, b, sizeof(float) * (size_t)cout);
        else   memset(o, 0, sizeof(float) * (size_t)cout);

        for (int k = 0; k < cin; k++) {
            const float  xv = xi[k];
            const float *wk = w + (size_t)k * cout;
            for (int j = 0; j < cout; j++) o[j] += xv * wk[j];
        }
    }
}

void transpose_into(float *dst, const float *src, int rows, int cols) {
    /* dst[cols,rows] = src[rows,cols]^T */
    for (int i = 0; i < rows; i++) {
        const float *s = src + (size_t)i * cols;
        for (int j = 0; j < cols; j++) dst[(size_t)j * rows + i] = s[j];
    }
}

void matmul_backward(float *dx, float *dw, float *db,
                     const float *dout, const float *x, const float *w,
                     int rows, int cin, int cout) {
    if (dx) {
        int i;
#pragma omp parallel for schedule(static) if (rows > 8)
        for (i = 0; i < rows; i++) {
            float       *dxi = dx   + (size_t)i * cin;
            const float *doi = dout + (size_t)i * cout;
            for (int k = 0; k < cin; k++) {
                const float *wk = w + (size_t)k * cout;
                float acc = 0.0f;
                for (int j = 0; j < cout; j++) acc += doi[j] * wk[j];
                dxi[k] = acc;
            }
        }
    }

    if (dw) {
        /* dW = x^T @ dout.  Transposing x once turns the accumulation into
         * the same "row of w, contiguous inner loop" pattern as the forward. */
        float *xt = (float *)malloc(sizeof(float) * (size_t)rows * (size_t)cin);
        if (!xt) { fprintf(stderr, "fatal: oom in matmul_backward\n"); exit(1); }
        transpose_into(xt, x, rows, cin);

        int k;
#pragma omp parallel for schedule(static) if (cin > 8)
        for (k = 0; k < cin; k++) {
            float       *dwk = dw + (size_t)k * cout;
            const float *xtk = xt + (size_t)k * rows;
            for (int i = 0; i < rows; i++) {
                const float  v   = xtk[i];
                const float *doi = dout + (size_t)i * cout;
                for (int j = 0; j < cout; j++) dwk[j] += v * doi[j];
            }
        }
        free(xt);
    }

    if (db) {
        int j;
#pragma omp parallel for schedule(static) if (cout > 8)
        for (j = 0; j < cout; j++) {
            float acc = 0.0f;
            for (int i = 0; i < rows; i++) acc += dout[(size_t)i * cout + j];
            db[j] += acc;
        }
    }
}

/* ======================================================================= */
/*  LayerNorm                                                              */
/* ======================================================================= */

void layernorm_forward(float *out, float *mean_out, float *rstd_out,
                       const float *x, const float *g, const float *b,
                       int rows, int C, float eps) {
    int r;
#pragma omp parallel for schedule(static) if (rows > 8)
    for (r = 0; r < rows; r++) {
        const float *xr = x   + (size_t)r * C;
        float       *or_ = out + (size_t)r * C;

        float mean = 0.0f;
        for (int i = 0; i < C; i++) mean += xr[i];
        mean /= (float)C;

        float var = 0.0f;
        for (int i = 0; i < C; i++) {
            const float d = xr[i] - mean;
            var += d * d;
        }
        var /= (float)C;

        const float rstd = 1.0f / sqrtf(var + eps);
        for (int i = 0; i < C; i++) {
            const float xhat = (xr[i] - mean) * rstd;
            or_[i] = xhat * g[i] + b[i];
        }
        mean_out[r] = mean;
        rstd_out[r] = rstd;
    }
}

void layernorm_backward(float *dx, float *dg, float *db,
                        const float *dout, const float *x, const float *g,
                        const float *mean, const float *rstd,
                        int rows, int C) {
    int r;
#pragma omp parallel for schedule(static) if (rows > 8)
    for (r = 0; r < rows; r++) {
        const float *xr   = x    + (size_t)r * C;
        const float *dor  = dout + (size_t)r * C;
        float       *dxr  = dx   + (size_t)r * C;
        const float  m    = mean[r];
        const float  rs   = rstd[r];

        /* dxhat = dout * gamma, and the two means the backward pass needs. */
        float sum_dxhat = 0.0f;
        float sum_dxhat_xhat = 0.0f;
        for (int i = 0; i < C; i++) {
            const float xhat  = (xr[i] - m) * rs;
            const float dxhat = dor[i] * g[i];
            sum_dxhat     += dxhat;
            sum_dxhat_xhat += dxhat * xhat;
        }
        sum_dxhat      /= (float)C;
        sum_dxhat_xhat /= (float)C;

        for (int i = 0; i < C; i++) {
            const float xhat  = (xr[i] - m) * rs;
            const float dxhat = dor[i] * g[i];
            dxr[i] = rs * (dxhat - sum_dxhat - xhat * sum_dxhat_xhat);
        }
    }

    /* gamma and beta are shared across rows.  Accumulating them inside the
     * row loop above would be a data race between threads, so the reduction
     * runs over the feature axis instead: each thread owns its own columns. */
    int i;
#pragma omp parallel for schedule(static) if (C > 8)
    for (i = 0; i < C; i++) {
        float sg = 0.0f;
        float sb = 0.0f;
        for (int rr = 0; rr < rows; rr++) {
            const float xhat = (x[(size_t)rr * C + i] - mean[rr]) * rstd[rr];
            const float dori = dout[(size_t)rr * C + i];
            sg += dori * xhat;
            sb += dori;
        }
        dg[i] += sg;
        db[i] += sb;
    }
}

/* ======================================================================= */
/*  GELU                                                                   */
/* ======================================================================= */

void gelu_forward(float *out, const float *x, int n) {
    for (int i = 0; i < n; i++) {
        const float v = x[i];
        const float u = SQRT_2_OVER_PI * (v + GELU_C * v * v * v);
        out[i] = 0.5f * v * (1.0f + tanhf(u));
    }
}

void gelu_backward(float *dx, const float *dout, const float *x, int n) {
    for (int i = 0; i < n; i++) {
        const float v = x[i];
        const float u = SQRT_2_OVER_PI * (v + GELU_C * v * v * v);
        const float t = tanhf(u);
        /* d/dx [ 0.5 x (1 + tanh(u)) ]
         *   = 0.5 (1 + tanh(u)) + 0.5 x (1 - tanh(u)^2) * u'(x)
         * u'(x) = sqrt(2/pi) * (1 + 3 * 0.044715 x^2) */
        const float du = SQRT_2_OVER_PI * (1.0f + 3.0f * GELU_C * v * v);
        dx[i] = dout[i] * (0.5f * (1.0f + t) + 0.5f * v * (1.0f - t * t) * du);
    }
}

/* ======================================================================= */
/*  residual add                                                           */
/* ======================================================================= */

void add_forward(float *out, const float *a, const float *b, int n) {
    for (int i = 0; i < n; i++) out[i] = a[i] + b[i];
}

void add_backward(float *da, float *db, const float *dout, int n) {
    if (da) memcpy(da, dout, sizeof(float) * (size_t)n);
    if (db) memcpy(db, dout, sizeof(float) * (size_t)n);
}

/* ======================================================================= */
/*  softmax / cross entropy                                                */
/* ======================================================================= */

void softmax_rows(float *x, int rows, int n) {
    for (int r = 0; r < rows; r++) {
        float *xr = x + (size_t)r * n;
        float mx = xr[0];
        for (int i = 1; i < n; i++) if (xr[i] > mx) mx = xr[i];
        double sum = 0.0;
        for (int i = 0; i < n; i++) {
            xr[i] = expf(xr[i] - mx);
            sum += (double)xr[i];
        }
        const float inv = (float)(1.0 / sum);
        for (int i = 0; i < n; i++) xr[i] *= inv;
    }
}

float crossentropy_forward(float *dlogits, const float *logits,
                           const int *targets, int rows, int V) {
    double total = 0.0;
    int r;

#pragma omp parallel for schedule(static) reduction(+ : total) if (rows > 8)
    for (r = 0; r < rows; r++) {
        const float *lr = logits  + (size_t)r * V;
        float       *dr = dlogits + (size_t)r * V;

        float mx = lr[0];
        for (int i = 1; i < V; i++) if (lr[i] > mx) mx = lr[i];

        double sum = 0.0;
        for (int i = 0; i < V; i++) {
            const float e = expf(lr[i] - mx);
            dr[i] = e;
            sum += (double)e;
        }
        const float inv = (float)(1.0 / sum);
        for (int i = 0; i < V; i++) dr[i] *= inv;

        const int t = targets[r];
        total += -log((double)dr[t] + 1e-30);

        dr[t] -= 1.0f;

        const float inv_rows = 1.0f / (float)rows;
        for (int i = 0; i < V; i++) dr[i] *= inv_rows;
    }

    return (float)(total / (double)rows);
}

/* ======================================================================= */
/*  misc                                                                   */
/* ======================================================================= */

float sum_floats(const float *x, int n) {
    double s = 0.0;
    for (int i = 0; i < n; i++) s += (double)x[i];
    return (float)s;
}

double sum_squares_double(const float *x, int n) {
    double s = 0.0;
    for (int i = 0; i < n; i++) s += (double)x[i] * (double)x[i];
    return s;
}
