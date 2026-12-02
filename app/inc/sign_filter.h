#pragma once

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SF_MAX_CLASSES 48

typedef struct {
    float    alpha;          // 0.5f    EMA weight of newest frame
    uint8_t  enter_pct;      // 55      smoothed p1 to START a hold
    uint8_t  stay_pct;       // 40      smoothed p1 to CONTINUE a hold / keep latch
    uint8_t  margin_pct;     // 12      p1 - p2 to start (all classes)
    uint32_t hold_us;        // 800000
    uint8_t  grace_frames;   // 2
    uint32_t stale_us;       // 700000
    uint8_t  cmd_enter_pct;  // 70      for classes in cmd_mask
    uint32_t cmd_hold_us;    // 1200000
} sign_filter_cfg_t;

typedef enum {
    SF_EV_NONE = 0,
    SF_EV_HOLDING,
    SF_EV_ACCEPT,
    SF_EV_RELEASE,
} sf_event_t;

typedef struct {
    int      cls;            // candidate / event class (-1 if none)
    uint8_t  p1_pct;
    uint8_t  p2_pct;
    uint32_t held_us;
    uint8_t  miss;
} sf_status_t;

typedef struct {
    sign_filter_cfg_t cfg;
    int      n;
    float    ema[SF_MAX_CLASSES];
    bool     ema_valid;
    int64_t  last_us;
    int      hold_cls;       // -1 = not holding
    uint32_t held_us;
    uint8_t  miss;
    bool     latched;
    int      last_accepted;  // -1 = none
    uint8_t  unlatch_cnt;
    int      none_idx;
    uint64_t cmd_mask;
} sign_filter_t;

void       sign_filter_default_cfg(sign_filter_cfg_t *cfg);
bool       sign_filter_init(sign_filter_t *f, const sign_filter_cfg_t *cfg,
                            int n, int none_idx, uint64_t cmd_mask);
void       sign_filter_reset(sign_filter_t *f);
sf_event_t sign_filter_update(sign_filter_t *f, const float *prob, int64_t now_us, sf_status_t *out);
float      sign_filter_renorm(float *p, int n, float min_mass);

#ifdef __cplusplus
}
#endif
