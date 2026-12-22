/* Desktop check of the C port: gcc -O2 -I../src test_host.c ../src/ppg2ecg.c -lm -o test_host && ./test_host */
#include <stdio.h>
#include <math.h>
#include "ppg2ecg.h"
#include "test_data.h"
static float dev[P2E_MAX_BEATS], work[P2E_MAX_BEATS], A[P2E_MAX_BEATS * P2E_CH], B[P2E_MAX_BEATS * P2E_CH];
int main(void) {
    p2e_init();
    int bad = 0;
    for (int w = 0; w < N_WIN; w++) {
        int o = win_off[w], n = win_off[w + 1] - o;
        float ec = 0, en = 0;
        bad |= p2e_calibrated(win_t_us + o, n, dev, work);
        for (int i = 0; i < n; i++) ec = fmaxf(ec, fabsf(dev[i] - ref_cal[o + i]));
        bad |= p2e_cnn(win_t_us + o, n, dev, A, B, work);
        for (int i = 0; i < n; i++) en = fmaxf(en, fabsf(dev[i] - ref_cnn[o + i]));
        printf("window %d beats %d  max|C - ONNX| ms: calibrated %.2e  cnn %.2e\n", w, n, ec, en);
        if (ec > 1e-2f || en > 1e-2f) bad = 1;
    }
    puts(bad ? "FAIL" : "PASS");
    return bad;
}
