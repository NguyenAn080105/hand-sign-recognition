/* Camera frame provider (see image_provider.h).
 *
 * Capture task (core 1, above the inference task): esp_camera_fb_get() -> copy the JPEG into the
 * back buffer -> swap it with the front buffer under a mutex. Readers copy the front buffer under
 * the same mutex, so the camera frame buffer is returned to the driver at once and the sensor
 * never waits for the model or for the WiFi.
 */
#include "image_provider.h"

#include <math.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <string.h>
#include "freertos/FreeRTOS.h"
#include "freertos/event_groups.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "jpeg_decoder.h"
#include "app_camera_esp.h"
#include "esp_camera.h"

static const char *TAG = "image_provider";

#define CAPTURE_FAILS_BEFORE_REINIT 30   // consecutive failures before the camera is restarted
#define CAPTURE_TASK_CORE  1             // with the camera driver and the inference
#define CAPTURE_TASK_PRIO  9             // above the inference task (8): frames are taken on time
#define CAPTURE_TASK_STACK 4096
#define GRAY_WAIT_MS       1000
#define MIN_DECODE_W       320           // the dataset was QVGA: decode to at least 320x240
#define MIN_DECODE_H       240
#define JPEG_WORK_SIZE     3100          // esp_jpeg's documented internal-RAM scratch size
#define SNAP_W             96
#define SNAP_H             96
#define SNAP_BYTES         (SNAP_W * SNAP_H)

typedef struct {
  uint8_t *buf;
  size_t cap;
  size_t len;
} jpeg_slot_t;

static SemaphoreHandle_t s_mtx = NULL;
// Wakes every reader waiting for a frame (set and cleared at once: a broadcast). Readers used to poll
// with vTaskDelay(pdMS_TO_TICKS(5)), which is 0 ticks at CONFIG_FREERTOS_HZ=100: they spun on the CPU.
static EventGroupHandle_t s_frame_evt = NULL;
#define FRAME_BIT BIT0
static jpeg_slot_t s_slot[2];   // [s_front] is readable, the other one is filled by the capture task
static int s_front = 0;
static volatile uint32_t s_seq = 0;   // number of the frame in the front slot, 0 = none yet
static bool s_running = false;

static uint32_t s_fail_count = 0;
static volatile float s_fps = 0;

static StaticSemaphore_t s_snap_mtx_buf;
static SemaphoreHandle_t s_snap_mtx = NULL;
static uint8_t *s_snap = NULL;
static uint32_t s_snap_seq = 0;
static atomic_bool s_snap_ready = false;
#ifndef CONFIG_JD_FASTDECODE_TABLE
// Reusable internal-RAM scratch for tjpgd (safe: only app_task calls image_provider_get_gray).
// When CONFIG_JD_FASTDECODE_TABLE is enabled, tjpgd requires ~65 KB, so let esp_jpeg manage it.
static uint8_t s_jpeg_work[JPEG_WORK_SIZE] __attribute__((aligned(4)));
#endif

static void *psram_alloc(size_t n) {
  return heap_caps_malloc_prefer(n, 2, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT, MALLOC_CAP_8BIT);
}

static bool slot_reserve(jpeg_slot_t *s, size_t n) {
  if (n <= s->cap) return true;
  n += n / 4;  // headroom: JPEG sizes vary from frame to frame
  uint8_t *b = psram_alloc(n);
  if (b == NULL) return false;
  heap_caps_free(s->buf);
  s->buf = b;
  s->cap = n;
  return true;
}

/* ===================== capture task ===================== */

// Counts a failed capture, logs it (first and every 10th) and restarts the camera after a run of them
static void note_capture_failure(const char *reason) {
  s_fail_count++;
  if (s_fail_count == 1 || s_fail_count % 10 == 0) {
    ESP_LOGE(TAG, "frame capture failed: %s (consecutive failures=%u)", reason, (unsigned)s_fail_count);
  }
  if (s_fail_count % CAPTURE_FAILS_BEFORE_REINIT == 0) {
    ESP_LOGW(TAG, "camera link seems lost after %u failures, reinitializing", (unsigned)s_fail_count);
    (void)app_camera_deinit();
    (void)app_camera_init();  // logs success or the reason of the failure
  }
}

static void capture_task(void *arg) {
  int64_t fps_t0 = esp_timer_get_time();
  int fps_n = 0;
  for (;;) {
    camera_fb_t *fb = esp_camera_fb_get();
    if (fb == NULL) {
      note_capture_failure("no frame buffer");
      vTaskDelay(pdMS_TO_TICKS(20));
      continue;
    }
    if (fb->format != PIXFORMAT_JPEG || fb->len < 4) {
      esp_camera_fb_return(fb);
      note_capture_failure("not a JPEG frame");
      vTaskDelay(pdMS_TO_TICKS(20));
      continue;
    }
    jpeg_slot_t *back = &s_slot[!s_front];  // only this task touches the back slot
    if (!slot_reserve(back, fb->len)) {
      esp_camera_fb_return(fb);
      note_capture_failure("no memory for the frame copy");
      vTaskDelay(pdMS_TO_TICKS(100));
      continue;
    }
    memcpy(back->buf, fb->buf, fb->len);
    back->len = fb->len;
    esp_camera_fb_return(fb);

    xSemaphoreTake(s_mtx, portMAX_DELAY);
    s_front = !s_front;
    s_seq++;
    xSemaphoreGive(s_mtx);
    xEventGroupSetBits(s_frame_evt, FRAME_BIT);  // releases the readers blocked on the bit
    xEventGroupClearBits(s_frame_evt, FRAME_BIT);

    if (s_fail_count > 0) {
      ESP_LOGI(TAG, "frame capture recovered after %u failures", (unsigned)s_fail_count);
      s_fail_count = 0;
    }
    fps_n++;
    const int64_t now = esp_timer_get_time();
    if (now - fps_t0 >= 2000000) {
      s_fps = fps_n * 1e6f / (float)(now - fps_t0);
      fps_t0 = now;
      fps_n = 0;
    }
  }
}

/* ===================== API ===================== */

esp_err_t image_provider_init(void) {
  if (s_running) return ESP_OK;
  if (s_mtx == NULL) s_mtx = xSemaphoreCreateMutex();
  if (s_frame_evt == NULL) s_frame_evt = xEventGroupCreate();
  if (!atomic_load_explicit(&s_snap_ready, memory_order_relaxed)) {
    if (s_snap_mtx == NULL) s_snap_mtx = xSemaphoreCreateMutexStatic(&s_snap_mtx_buf);
    if (s_snap == NULL) s_snap = psram_alloc(SNAP_BYTES);
    if (s_snap_mtx != NULL && s_snap != NULL) {
      atomic_store_explicit(&s_snap_ready, true, memory_order_release);
    }
  }
  if (s_mtx == NULL || s_frame_evt == NULL) return ESP_ERR_NO_MEM;

  esp_err_t err = app_camera_init();  // logs the reason on failure
  if (err != ESP_OK) return err;
  s_fail_count = 0;
  if (xTaskCreatePinnedToCore(capture_task, "cam_grab", CAPTURE_TASK_STACK, NULL, CAPTURE_TASK_PRIO, NULL,
                              CAPTURE_TASK_CORE) != pdPASS) {
    ESP_LOGE(TAG, "failed to create the capture task");
    app_camera_deinit();
    return ESP_ERR_NO_MEM;
  }
  s_running = true;
  ESP_LOGI(TAG, "capture task started (core %d, priority %d)", CAPTURE_TASK_CORE, CAPTURE_TASK_PRIO);
  return ESP_OK;
}

void image_provider_deinit(void) {
  if (!s_running) (void)app_camera_deinit();
}

float image_provider_fps(void) { return s_fps; }

void image_provider_publish_gray(const uint8_t *gray, int w, int h) {
  static uint32_t published_frames = 0;
  if (!gray || w <= 0 || h <= 0) return;
  if (w == SNAP_W && h == SNAP_H && atomic_load_explicit(&s_snap_ready, memory_order_acquire)) {
    if (xSemaphoreTake(s_snap_mtx, pdMS_TO_TICKS(5)) == pdTRUE) {
      memcpy(s_snap, gray, SNAP_BYTES);
      s_snap_seq++;
      xSemaphoreGive(s_snap_mtx);
    }
  }
  published_frames++;
  if (published_frames % 25 == 0) {
    const int total = w * h;
    uint32_t sum = 0;
    uint64_t sum_sq = 0;
    uint8_t vmin = 255, vmax = 0;
    for (int k = 0; k < total; k++) {
      const uint8_t v = gray[k];
      sum += v;
      sum_sq += (uint64_t)v * v;
      if (v < vmin) vmin = v;
      if (v > vmax) vmax = v;
    }
    const float mean = (float)sum / (float)total;
    float var = (float)sum_sq / (float)total - mean * mean;
    if (var < 0.0f) var = 0.0f;
    ESP_LOGI(TAG, "INPUT seq=%u mean=%.1f std=%.1f min=%u max=%u",
             (unsigned)s_snap_seq, mean, sqrtf(var), (unsigned)vmin, (unsigned)vmax);
  }
}

bool image_provider_copy_last_gray(uint8_t *dst, size_t len, uint32_t *seq_out) {
  if (!dst || len < SNAP_BYTES || !atomic_load_explicit(&s_snap_ready, memory_order_acquire)) return false;
  if (xSemaphoreTake(s_snap_mtx, pdMS_TO_TICKS(50)) != pdTRUE) return false;
  const bool ok = (s_snap_seq != 0);
  if (ok) {
    memcpy(dst, s_snap, SNAP_BYTES);
    if (seq_out) *seq_out = s_snap_seq;
  }
  xSemaphoreGive(s_snap_mtx);
  return ok;
}

esp_err_t image_provider_get_jpeg(uint8_t **buf, size_t *cap, size_t *len, uint32_t *seq, uint32_t wait_ms) {
  if (!buf || !cap || !len || !seq) return ESP_ERR_INVALID_ARG;
  if (s_mtx == NULL || s_frame_evt == NULL) return ESP_ERR_INVALID_STATE;
  const int64_t end = esp_timer_get_time() + (int64_t)wait_ms * 1000;
  for (;;) {
    if (s_seq != 0 && s_seq != *seq) {
      esp_err_t err = ESP_OK;
      xSemaphoreTake(s_mtx, portMAX_DELAY);
      const jpeg_slot_t *f = &s_slot[s_front];
      if (f->len > *cap) {  // grow the caller's buffer
        uint8_t *b = psram_alloc(f->len + f->len / 4);
        if (b) {
          heap_caps_free(*buf);
          *buf = b;
          *cap = f->len + f->len / 4;
        }
      }
      if (f->len <= *cap) {
        memcpy(*buf, f->buf, f->len);
        *len = f->len;
        *seq = s_seq;
      } else {
        err = ESP_ERR_NO_MEM;
      }
      xSemaphoreGive(s_mtx);
      return err;
    }
    if (esp_timer_get_time() >= end) return ESP_ERR_TIMEOUT;
    // Sleep until the next frame. At most 1 tick, so a frame that arrives between the check above
    // and this wait (its broadcast missed) costs one tick, not a frame period.
    (void)xEventGroupWaitBits(s_frame_evt, FRAME_BIT, pdFALSE, pdFALSE, 1);
  }
}

/* ===================== frame for the model ===================== */

// Smallest decode (1/8, 1/4, 1/2, 1/1) that still gives at least 320x240, like the dataset
static esp_jpeg_image_scale_t pick_scale(int w, int h) {
  if ((w >> 3) >= MIN_DECODE_W && (h >> 3) >= MIN_DECODE_H) return JPEG_IMAGE_SCALE_1_8;
  if ((w >> 2) >= MIN_DECODE_W && (h >> 2) >= MIN_DECODE_H) return JPEG_IMAGE_SCALE_1_4;
  if ((w >> 1) >= MIN_DECODE_W && (h >> 1) >= MIN_DECODE_H) return JPEG_IMAGE_SCALE_1_2;
  return JPEG_IMAGE_SCALE_0;
}

esp_err_t image_provider_get_gray(int out_w, int out_h, uint8_t *out) {
  static uint8_t *jpg = NULL;  // only the application task calls this
  static size_t jpg_cap = 0;
  static uint32_t seq = 0;
  static uint8_t *rgb = NULL;  // decoded frame, RGB888
  static size_t rgb_cap = 0;
  static uint32_t timeouts = 0;
  static bool first_logged = false;

  if (out == NULL || out_w <= 0 || out_h <= 0) {
    ESP_LOGE(TAG, "invalid arguments: out=%p size=%dx%d", (void *)out, out_w, out_h);
    return ESP_ERR_INVALID_ARG;
  }
  if (!s_running) return ESP_ERR_INVALID_STATE;

  size_t len = 0;
  esp_err_t err = image_provider_get_jpeg(&jpg, &jpg_cap, &len, &seq, GRAY_WAIT_MS);
  if (err != ESP_OK) {
    timeouts++;
    if (timeouts == 1 || timeouts % 10 == 0) {
      ESP_LOGE(TAG, "no new camera frame: %s (consecutive=%u)", esp_err_to_name(err), (unsigned)timeouts);
    }
    return err;
  }
  timeouts = 0;

  const int64_t t0 = esp_timer_get_time();
  esp_jpeg_image_cfg_t cfg = {
      .indata = jpg,
      .indata_size = len,
      .out_format = JPEG_IMAGE_FORMAT_RGB888,
      .out_scale = JPEG_IMAGE_SCALE_0,
#ifndef CONFIG_JD_FASTDECODE_TABLE
      .advanced = {.working_buffer = s_jpeg_work, .working_buffer_size = sizeof(s_jpeg_work)},
#endif
  };
  esp_jpeg_image_output_t info;
  if (esp_jpeg_get_image_info(&cfg, &info) != ESP_OK) {
    ESP_LOGW(TAG, "corrupt JPEG frame (%u bytes), skipped", (unsigned)len);
    return ESP_FAIL;
  }
  cfg.out_scale = pick_scale(info.width, info.height);
  if (esp_jpeg_get_image_info(&cfg, &info) != ESP_OK) return ESP_FAIL;
  if (info.output_len > rgb_cap) {
    heap_caps_free(rgb);
    rgb = psram_alloc(info.output_len);
    rgb_cap = rgb ? info.output_len : 0;
    if (rgb == NULL) {
      ESP_LOGE(TAG, "no memory for the decoded frame (%u bytes)", (unsigned)info.output_len);
      return ESP_ERR_NO_MEM;
    }
  }
  cfg.outbuf = rgb;
  cfg.outbuf_size = rgb_cap;
  if (esp_jpeg_decode(&cfg, &info) != ESP_OK) {
    ESP_LOGW(TAG, "JPEG decode failed (%u bytes), frame skipped", (unsigned)len);
    return ESP_FAIL;
  }

  // Center square, box-averaged to out_w x out_h; gray = 0.299 R + 0.587 G + 0.114 B (as OpenCV)
  const int W = info.width, H = info.height;
  const int S = (W < H) ? W : H;
  const int x0 = (W - S) / 2, y0 = (H - S) / 2;
  for (int i = 0; i < out_h; i++) {
    int ys = y0 + i * S / out_h, ye = y0 + (i + 1) * S / out_h;
    if (ye <= ys) ye = ys + 1;
    for (int j = 0; j < out_w; j++) {
      int xs = x0 + j * S / out_w, xe = x0 + (j + 1) * S / out_w;
      if (xe <= xs) xe = xs + 1;
      uint32_t sum = 0;
      for (int y = ys; y < ye; y++) {
        const uint8_t *p = rgb + ((size_t)y * W + xs) * 3;
        for (int x = xs; x < xe; x++, p += 3) sum += (77u * p[0] + 150u * p[1] + 29u * p[2]) >> 8;
      }
      out[i * out_w + j] = (uint8_t)(sum / (uint32_t)((ye - ys) * (xe - xs)));
    }
  }

  if (!first_logged) {
    first_logged = true;
    ESP_LOGI(TAG, "first frame: JPEG %u bytes, decoded %dx%d (1/%d), crop %d -> %dx%d gray in %d ms",
             (unsigned)len, W, H, 1 << cfg.out_scale, S, out_w, out_h,
             (int)((esp_timer_get_time() - t0) / 1000));
  }
  return ESP_OK;
}
