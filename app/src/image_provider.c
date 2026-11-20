/* Camera frame provider, adapted from the esp-tflite-micro examples (Apache-2.0).
 * Grabs a QVGA grayscale frame, center-crops it to a square and downsamples it by box
 * averaging (same as cv2.INTER_AREA in the training notebook).
 */
#include "image_provider.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "esp_log.h"
#include "app_camera_esp.h"
#include "esp_camera.h"

// Consecutive capture failures after which the camera is deinitialized and initialized again.
#define CAPTURE_FAILS_BEFORE_REINIT 30

static const char *TAG = "image_provider";

static uint32_t s_fail_count = 0;
static bool s_first_frame_logged = false;

esp_err_t image_provider_init(void) {
  esp_err_t err = app_camera_init();  // logs the reason on failure
  if (err == ESP_OK) {
    s_fail_count = 0;
    s_first_frame_logged = false;
  }
  return err;
}

// Records a failed capture, logs it (first failure and then every 10th) and supervises the
// camera link: a long run of failures triggers a re-initialization.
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

esp_err_t image_provider_get_gray(int out_w, int out_h, uint8_t *out) {
  if (out == NULL || out_w <= 0 || out_h <= 0) {
    ESP_LOGE(TAG, "invalid arguments: out=%p size=%dx%d", (void *)out, out_w, out_h);
    return ESP_ERR_INVALID_ARG;
  }

  camera_fb_t *fb = esp_camera_fb_get();
  if (fb == NULL) {
    note_capture_failure("no frame buffer");
    return ESP_FAIL;
  }
  if (fb->format != PIXFORMAT_GRAYSCALE) {
    esp_camera_fb_return(fb);
    note_capture_failure("camera is not in grayscale mode");
    return ESP_ERR_INVALID_STATE;
  }

  const int W = fb->width, H = fb->height;
  const uint8_t *src = fb->buf;
  const int S = (W < H) ? W : H;  // side of the square crop
  const int x0 = (W - S) / 2, y0 = (H - S) / 2;

  for (int i = 0; i < out_h; i++) {
    int ys = y0 + i * S / out_h, ye = y0 + (i + 1) * S / out_h;
    if (ye <= ys) ye = ys + 1;
    for (int j = 0; j < out_w; j++) {
      int xs = x0 + j * S / out_w, xe = x0 + (j + 1) * S / out_w;
      if (xe <= xs) xe = xs + 1;
      uint32_t sum = 0;
      for (int y = ys; y < ye; y++) {
        const uint8_t *row = src + y * W;
        for (int x = xs; x < xe; x++) sum += row[x];
      }
      out[i * out_w + j] = (uint8_t)(sum / (uint32_t)((ye - ys) * (xe - xs)));
    }
  }
  esp_camera_fb_return(fb);

  if (s_fail_count > 0) {
    ESP_LOGI(TAG, "frame capture recovered after %u failures", (unsigned)s_fail_count);
    s_fail_count = 0;
  }
  if (!s_first_frame_logged) {
    ESP_LOGI(TAG, "first frame captured: %dx%d grayscale -> %dx%d", W, H, out_w, out_h);
    s_first_frame_logged = true;
  }
  return ESP_OK;
}
