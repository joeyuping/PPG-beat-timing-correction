// On-device benchmark: latency, memory and agreement with the desktop models, then an endless
// idle / calibrated / CNN cycle for a current meter. Wi-Fi and Bluetooth are never started; one core is used.
#include <Arduino.h>
#include <algorithm>
#include <esp_heap_caps.h>
#include <esp_timer.h>
#include "ppg2ecg.h"
#include "test_data.h"

static const int PIN_CAL = 25, PIN_CNN = 26;  // high while that model runs (markers for the current logger)
static const uint32_t PHASE_MS = 15000;
static float dev[P2E_MAX_BEATS], work_[P2E_MAX_BEATS];
static float *A, *B;

static int run(int model, int w) {
    const int o = win_off[w], n = win_off[w + 1] - o;
    return model ? p2e_cnn(win_t_us + o, n, dev, A, B, work_) : p2e_calibrated(win_t_us + o, n, dev, work_);
}

static void bench(int model, int w, int reps) {
    static int64_t us[64];
    const int o = win_off[w], n = win_off[w + 1] - o;
    const float *ref = (model ? ref_cnn : ref_cal) + o;
    int rc = run(model, w);  // warm-up; also the output that is checked
    float err = 0;
    for (int i = 0; i < n; i++) err = fmaxf(err, fabsf(dev[i] - ref[i]));
    for (int r = 0; r < reps; r++) {
        int64_t t0 = esp_timer_get_time();
        rc |= run(model, w);
        us[r] = esp_timer_get_time() - t0;
    }
    std::sort(us, us + reps);
    Serial.printf("{\"type\":\"latency\",\"model\":\"%s\",\"window\":%d,\"beats\":%d,\"reps\":%d,\"rc\":%d,"
                  "\"median_us\":%lld,\"min_us\":%lld,\"max_us\":%lld,\"max_abs_err_ms\":%.6f}\n",
                  model ? "cnn" : "calibrated", w, n, reps, rc, us[reps / 2], us[0], us[reps - 1], err);
}

void setup() {
    Serial.begin(115200);
    delay(1500);
    pinMode(PIN_CAL, OUTPUT);
    pinMode(PIN_CNN, OUTPUT);
    int nmax = 0;
    for (int w = 0; w < N_WIN; w++) nmax = std::max(nmax, win_off[w + 1] - win_off[w]);
    const size_t bytes = (size_t)nmax * P2E_CH * sizeof(float);
    A = (float *)heap_caps_malloc(bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    B = (float *)heap_caps_malloc(bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    Serial.printf("\n{\"type\":\"chip\",\"model\":\"%s\",\"rev\":%d,\"cores\":%d,\"cpu_mhz\":%u,\"flash_bytes\":%u,"
                  "\"psram_bytes\":%u,\"sketch_bytes\":%u,\"free_heap\":%u,\"cnn_buffer_bytes\":%u,\"sdk\":\"%s\"}\n",
                  ESP.getChipModel(), ESP.getChipRevision(), ESP.getChipCores(), (unsigned)getCpuFrequencyMhz(),
                  (unsigned)ESP.getFlashChipSize(), (unsigned)ESP.getPsramSize(), (unsigned)ESP.getSketchSize(),
                  (unsigned)ESP.getFreeHeap(), (unsigned)(2 * bytes), ESP.getSdkVersion());
    if (!A || !B) {
        Serial.println("{\"type\":\"error\",\"msg\":\"CNN buffers do not fit in internal RAM\"}");
        while (true) delay(1000);
    }
    p2e_init();
    for (int w = 0; w < N_WIN; w++) bench(0, w, 50);
    for (int w = 0; w < N_WIN; w++) bench(1, w, 10);
    Serial.printf("{\"type\":\"done\",\"stack_free_bytes\":%u}\n", (unsigned)uxTaskGetStackHighWaterMark(NULL));
    Serial.flush();
}

static void phase(int model) {
    const int pin = model ? PIN_CNN : PIN_CAL, w = N_WIN / 2;  // close to the cohort's median beat count
    digitalWrite(pin, HIGH);
    for (uint32_t t0 = millis(); millis() - t0 < PHASE_MS;) run(model, w);
    digitalWrite(pin, LOW);
}

void loop() {
    delay(PHASE_MS);
    phase(0);
    delay(PHASE_MS);
    phase(1);
}
