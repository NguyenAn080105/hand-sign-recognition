#include "sign_filter.h"

#include <math.h>
#include <string.h>

// Threshold and margin comparisons intentionally operate on rounded integer percentages (0..100).
static uint8_t to_pct(float v)
{
    if (!isfinite(v) || v <= 0.0f) return 0;
    if (v >= 1.0f) return 100;
    int p = (int)(v * 100.0f + 0.5f);
    return (uint8_t)(p > 100 ? 100 : p);
}

static bool is_cmd_class(const sign_filter_t *f, int c)
{
    return c >= 0 && c < 64 && ((f->cmd_mask & (1ULL << (unsigned)c)) != 0ULL);
}

static void fill_status(sf_status_t *out, int cls, uint8_t p1, uint8_t p2, uint32_t held_us, uint8_t miss)
{
    if (!out) return;
    out->cls = cls;
    out->p1_pct = p1;
    out->p2_pct = p2;
    out->held_us = held_us;
    out->miss = miss;
}

void sign_filter_default_cfg(sign_filter_cfg_t *cfg)
{
    if (!cfg) return;
    cfg->alpha = 0.5f;
    cfg->enter_pct = 55;
    cfg->stay_pct = 40;
    cfg->margin_pct = 12;
    cfg->hold_us = 800000U;
    cfg->grace_frames = 2;
    cfg->stale_us = 700000U;
    cfg->cmd_enter_pct = 70;
    cfg->cmd_hold_us = 1200000U;
}

bool sign_filter_init(sign_filter_t *f, const sign_filter_cfg_t *cfg,
                      int n, int none_idx, uint64_t cmd_mask)
{
    if (!f || n < 1 || n > SF_MAX_CLASSES) return false;
    memset(f, 0, sizeof(*f));
    if (cfg) {
        f->cfg = *cfg;
    } else {
        sign_filter_default_cfg(&f->cfg);
    }
    if (!isfinite(f->cfg.alpha)) f->cfg.alpha = 0.5f;
    else if (f->cfg.alpha < 0.0f) f->cfg.alpha = 0.0f;
    else if (f->cfg.alpha > 1.0f) f->cfg.alpha = 1.0f;
    if (f->cfg.grace_frames > 254) f->cfg.grace_frames = 254;
    f->n = n;
    f->none_idx = (none_idx >= 0 && none_idx < n) ? none_idx : -1;
    f->cmd_mask = cmd_mask;
    sign_filter_reset(f);
    return true;
}

void sign_filter_reset(sign_filter_t *f)
{
    if (!f) return;
    memset(f->ema, 0, sizeof(f->ema));
    f->ema_valid = false;
    f->last_us = 0;
    f->hold_cls = -1;
    f->held_us = 0;
    f->miss = 0;
    f->latched = false;
    f->last_accepted = -1;
    f->unlatch_cnt = 0;
}

float sign_filter_renorm(float *p, int n, float min_mass)
{
    if (!p || n <= 0) return 0.0f;
    float s = 0.0f;
    for (int i = 0; i < n; i++) {
        if (isfinite(p[i]) && p[i] > 0.0f) s += p[i];
        else p[i] = 0.0f;
    }
    if (s >= min_mass && s < 0.999f) {
        const float k = 1.0f / s;
        for (int i = 0; i < n; i++) p[i] *= k;
    }
    return s;
}

sf_event_t sign_filter_update(sign_filter_t *f, const float *prob, int64_t now_us, sf_status_t *out)
{
    if (!f || !prob || f->n < 1 || f->n > SF_MAX_CLASSES) {
        fill_status(out, -1, 0, 0, 0, 0);
        return SF_EV_NONE;
    }

    // 0. Sanitize inputs
    float p[SF_MAX_CLASSES];
    for (int i = 0; i < f->n; i++) {
        p[i] = (isfinite(prob[i]) && prob[i] > 0.0f) ? prob[i] : 0.0f;
    }

    // 1. Timing & EMA
    const int64_t raw_dt = now_us - f->last_us;
    f->last_us = now_us;
    uint32_t dt = 0;
    bool seeded = false;
    if (!f->ema_valid || raw_dt < 0 || raw_dt > (int64_t)f->cfg.stale_us) {
        memcpy(f->ema, p, (size_t)f->n * sizeof(float));
        f->ema_valid = true;
        dt = 0;
        seeded = true;
    } else {
        dt = (uint32_t)raw_dt;
        const float a = f->cfg.alpha;
        const float b = 1.0f - a;
        for (int i = 0; i < f->n; i++) {
            f->ema[i] = a * p[i] + b * f->ema[i];
        }
    }

    // 2. Rank top-1 and top-2 from EMA (ties go to lowest index)
    int c1 = 0, c2 = -1;
    for (int i = 1; i < f->n; i++) {
        if (f->ema[i] > f->ema[c1]) {
            c2 = c1;
            c1 = i;
        } else if (c2 < 0 || f->ema[i] > f->ema[c2]) {
            c2 = i;
        }
    }
    const uint8_t p1 = to_pct(f->ema[c1]);
    const uint8_t p2 = (c2 >= 0) ? to_pct(f->ema[c2]) : 0;

    // Seed frame drops any active hold and returns RELEASE without starting a new hold
    if (seeded && f->hold_cls >= 0) {
        const int dropped = f->hold_cls;
        const uint32_t prev_held = f->held_us;
        const uint8_t prev_miss = f->miss;
        f->hold_cls = -1;
        f->held_us = 0;
        f->miss = 0;
        fill_status(out, dropped, p1, p2, prev_held, prev_miss);
        return SF_EV_RELEASE;
    }

    // 3. Unlatch (every frame while latched)
    if (f->latched) {
        if (c1 != f->last_accepted || p1 < f->cfg.stay_pct) {
            if (f->unlatch_cnt < 255) f->unlatch_cnt++;
            if ((int)f->unlatch_cnt > (int)f->cfg.grace_frames) {
                f->latched = false;
                f->last_accepted = -1;
                f->unlatch_cnt = 0;
            }
        } else {
            f->unlatch_cnt = 0;
        }
    }

    // 4. Holding state
    if (f->hold_cls >= 0) {
        const bool is_cmd = is_cmd_class(f, f->hold_cls);
        const uint32_t target_hold = is_cmd ? f->cfg.cmd_hold_us : f->cfg.hold_us;
        if (c1 == f->hold_cls && p1 >= f->cfg.stay_pct) {
            const bool fresh_ok = !is_cmd || to_pct(p[f->hold_cls]) >= f->cfg.stay_pct;
            if (f->miss == 0 && fresh_ok) f->held_us += dt;  // do not credit miss-to-recovery or released cmd frame
            f->miss = 0;
            if (f->held_us >= target_hold && fresh_ok) {
                const int acc_cls = f->hold_cls;
                const uint32_t acc_held = f->held_us;
                f->latched = true;
                f->last_accepted = acc_cls;
                f->unlatch_cnt = 0;
                f->hold_cls = -1;
                f->held_us = 0;
                f->miss = 0;
                fill_status(out, acc_cls, p1, p2, acc_held, 0);
                return SF_EV_ACCEPT;
            }
            fill_status(out, f->hold_cls, p1, p2, f->held_us, f->miss);
            return SF_EV_NONE;
        }
        if (f->miss < 255) f->miss++;
        if ((int)f->miss > (int)f->cfg.grace_frames) {
            const int rel_cls = f->hold_cls;
            const uint32_t rel_held = f->held_us;
            const uint8_t rel_miss = f->miss;
            f->hold_cls = -1;
            f->held_us = 0;
            f->miss = 0;
            fill_status(out, rel_cls, p1, p2, rel_held, rel_miss);
            return SF_EV_RELEASE;
        }
        fill_status(out, f->hold_cls, p1, p2, f->held_us, f->miss);
        return SF_EV_NONE;
    }

    // 5. Not holding: check start conditions
    const uint8_t enter = is_cmd_class(f, c1) ? f->cfg.cmd_enter_pct : f->cfg.enter_pct;
    if (c1 != f->none_idx &&
        p1 >= enter &&
        (int)p1 - (int)p2 >= (int)f->cfg.margin_pct &&
        !(f->latched && c1 == f->last_accepted)) {
        f->hold_cls = c1;
        f->held_us = 0;
        f->miss = 0;
        fill_status(out, f->hold_cls, p1, p2, 0, 0);
        return SF_EV_HOLDING;
    }

    fill_status(out, -1, p1, p2, 0, 0);
    return SF_EV_NONE;
}
