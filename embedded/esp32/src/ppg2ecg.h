/* PPG beat times -> per-beat timing deviation (ms). Portable C99, float32, no dynamic allocation.
 * The two intervals-only models of ppg2ecg.networks (Python); corrected beat time = PPG beat time - deviation. */
#ifndef PPG2ECG_H
#define PPG2ECG_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define P2E_MAX_BEATS 768  /* 300 s at up to 150 bpm */
#define P2E_CH 32

void p2e_init(void); /* builds the GELU table; call once */

/* t_us: n beat times in microseconds; dev_ms: n outputs. work: at least n floats. Return 0 on success. */
int p2e_calibrated(const int32_t *t_us, int n, float *dev_ms, float *work);

/* buf_a, buf_b: n * P2E_CH floats each. work: at least n floats. */
int p2e_cnn(const int32_t *t_us, int n, float *dev_ms, float *buf_a, float *buf_b, float *work);
#ifdef __cplusplus
}
#endif
#endif
