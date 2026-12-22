#include "ppg2ecg.h"
#include "model_data.h"
#include <math.h>

#define IBI_SCALE 50.0f
#define DEV_SCALE 20.0f

/* GELU(x) = max(x, 0) - r(|x|); r is smooth, even and below 3e-7 beyond |x| = 5.2: linear table. */
#define GELU_N 1024
#define GELU_MAX 5.5f
static float gelu_tab[GELU_N + 2];

void p2e_init(void) {
    for (int i = 0; i < GELU_N + 2; i++) {
        double x = (double)i * GELU_MAX / GELU_N;
        gelu_tab[i] = (float)(0.5 * x * erfc(x / 1.4142135623730951));
    }
}

static inline float gelu(float x) {
    float a = x < 0.0f ? -x : x, p = x > 0.0f ? x : 0.0f;
    if (a >= GELU_MAX) return p;
    float u = a * (GELU_N / GELU_MAX);
    int i = (int)u;
    float f = u - (float)i;
    return p - (gelu_tab[i] + f * (gelu_tab[i + 1] - gelu_tab[i]));
}

static inline float ibi_ms(const int32_t *t, int i) { return (float)(t[i + 1] - t[i]) * 1e-3f; }

/* k-th smallest (Hoare quickselect); reorders v */
static float kth(float *v, int n, int k) {
    int lo = 0, hi = n - 1;
    while (lo < hi) {
        float p = v[(lo + hi) / 2];
        int i = lo, j = hi;
        while (i <= j) {
            while (v[i] < p) i++;
            while (v[j] > p) j--;
            if (i <= j) { float s = v[i]; v[i] = v[j]; v[j] = s; i++; j--; }
        }
        if (k <= j) hi = j;
        else if (k >= i) lo = i;
        else break;
    }
    return v[k];
}

static float median(float *v, int n) {
    float m = kth(v, n, n / 2);
    return (n & 1) ? m : 0.5f * (m + kth(v, n, n / 2 - 1));
}

/* Pearson correlation of v[0..m-2] with v[1..m-1], where v(i) is given by GET */
#define AC1(out, m, GET) do {                                                      \
        float sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0; int q = (m) - 1;          \
        for (int i = 0; i < q; i++) { sa += GET(i); sb += GET(i + 1); }            \
        sa /= q; sb /= q;                                                          \
        for (int i = 0; i < q; i++) {                                              \
            float a = GET(i) - sa, b = GET(i + 1) - sb;                            \
            saa += a * a; sbb += b * b; sab += a * b; }                            \
        out = (saa > 0 && sbb > 0) ? sab / sqrtf(saa * sbb) : 0.0f; } while (0)

int p2e_calibrated(const int32_t *t, int n, float *dev, float *c) {
    int m = n - 1; /* intervals */
    if (m < 4 || n > P2E_MAX_BEATS) return -1;
    for (int i = 0; i < m; i++) c[i] = ibi_ms(t, i);
    float med = median(c, m);
    float mean = 0, ss = 0, sd2 = 0;
    for (int i = 0; i < m; i++) { c[i] = ibi_ms(t, i) - med; mean += c[i]; }
    mean /= m;
    for (int i = 0; i < m; i++) { float e = c[i] - mean; ss += e * e; }
    for (int i = 0; i < m - 1; i++) { float d = c[i + 1] - c[i]; sd2 += d * d; }
    float sd = fmaxf(sqrtf(ss / (m - 1)), 1e-3f), rm = fmaxf(sqrtf(sd2 / (m - 1)), 1e-3f);

    float z[CAL_NZ], h[CAL_HIDDEN], w[CAL_NX + 1];
    z[0] = med * 1e-3f; z[1] = logf(sd); z[2] = logf(rm); z[5] = z[2] - z[1];
#define GC(i) c[i]
#define GD(i) (c[(i) + 1] - c[i])
    AC1(z[3], m, GC);
    AC1(z[4], m - 1, GD);
    for (int j = 0; j < CAL_NZ; j++) z[j] = (z[j] - cal_z_mean[j]) / cal_z_std[j];
    for (int k = 0; k < CAL_HIDDEN; k++) {
        float a = cal_b1[k];
        for (int j = 0; j < CAL_NZ; j++) a += cal_w1[k * CAL_NZ + j] * z[j];
        h[k] = tanhf(a);
    }
    for (int k = 0; k <= CAL_NX; k++) {
        float a = cal_base[k] + cal_b2[k];
        for (int j = 0; j < CAL_HIDDEN; j++) a += cal_w2[k * CAL_HIDDEN + j] * h[j];
        w[k] = a * (k < CAL_NX ? DEV_SCALE / IBI_SCALE : DEV_SCALE);
    }
    /* inputs of beat i: previous, next, second previous, second next interval; 0 outside the run */
    for (int i = 0; i < n; i++) {
        float y = w[4];
        if (i >= 1) y += w[0] * c[i - 1];
        if (i < m) y += w[1] * c[i];
        if (i >= 2) y += w[2] * c[i - 2];
        if (i + 1 < m) y += w[3] * c[i + 1];
        dev[i] = y;
    }
    return 0;
}

static inline float dot32(const float *a, const float *b) {
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (int i = 0; i < P2E_CH; i += 4) {
        s0 += a[i] * b[i]; s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2]; s3 += a[i + 3] * b[i + 3];
    }
    return (s0 + s1) + (s2 + s3);
}

int p2e_cnn(const int32_t *t, int n, float *dev, float *A, float *B, float *x) {
    int m = n - 1;
    if (m < 1 || n > P2E_MAX_BEATS) return -1;
    for (int i = 0; i < m; i++) x[i] = ibi_ms(t, i);
    float med = median(x, m);
    x[0] = 0.0f;
    for (int i = 0; i < m; i++) x[i + 1] = (ibi_ms(t, i) - med) / IBI_SCALE;

    /* activations are stored beat-major [n][32]; weights [out][tap][in] */
    for (int i = 0; i < n; i++)
        for (int o = 0; o < P2E_CH; o++) {
            float a = cnn_b0[o];
            for (int k = 0; k < CNN_KERNEL; k++) {
                int j = i + k - CNN_KERNEL / 2;
                if (j >= 0 && j < n) a += cnn_w0[o * CNN_KERNEL + k] * x[j];
            }
            A[i * P2E_CH + o] = gelu(a);
        }
    for (int l = 0; l < CNN_LAYERS - 1; l++) {
        const float *W = cnn_w[l], *b = cnn_b[l];
        int d = cnn_dilation[l + 1];
        for (int i = 0; i < n; i++)
            for (int o = 0; o < P2E_CH; o++) {
                float a = b[o];
                const float *wo = W + o * CNN_KERNEL * P2E_CH;
                for (int k = 0; k < CNN_KERNEL; k++) {
                    int j = i + (k - CNN_KERNEL / 2) * d;
                    if (j >= 0 && j < n) a += dot32(wo + k * P2E_CH, A + j * P2E_CH);
                }
                B[i * P2E_CH + o] = gelu(a);
            }
        float *s = A; A = B; B = s;
    }
    for (int i = 0; i < n; i++) dev[i] = (cnn_head_b + dot32(cnn_head_w, A + i * P2E_CH)) * DEV_SCALE;
    return 0;
}
