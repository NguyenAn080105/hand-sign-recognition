/* Nhom CE340.R11 – sua tu vi du person_detection (esp-tflite-micro 1.4.1), Apache-2.0
 * Thay doi: bo phan hien thi LCD; lay anh xam QVGA, cat giua + thu nho kieu "area"
 * giong cv2.INTER_AREA trong notebook train.
 */
#include "image_provider.h"

#include <stddef.h>
#include <stdint.h>
#include "esp_log.h"
#include "app_camera_esp.h"
#if __has_include("esp_camera.h")
#include "esp_camera.h"
#endif
#include "esp_main.h"

static const char* TAG = "app_camera";

TfLiteStatus InitCamera() {
#if CLI_ONLY_INFERENCE
  ESP_LOGI(TAG, "CLI_ONLY_INFERENCE enabled, skipping camera init");
  return kTfLiteOk;
#else
  if (app_camera_init() != 0) {
    MicroPrintf("Camera init failed\n");
    return kTfLiteError;
  }
  MicroPrintf("Camera Initialized\n");
  return kTfLiteOk;
#endif
}

void image_provider_get_display_buf(uint16_t **buf, uint32_t *w, uint32_t *h) {
  *buf = NULL; *w = 0; *h = 0;   // kit khong co LCD
}

TfLiteStatus GetGrayImage(int out_w, int out_h, uint8_t* out) {
#if ESP_CAMERA_SUPPORTED && !CLI_ONLY_INFERENCE
  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) {
    ESP_LOGE(TAG, "Camera capture failed");
    return kTfLiteError;
  }
  if (fb->format != PIXFORMAT_GRAYSCALE) {
    ESP_LOGE(TAG, "Camera khong o che do anh xam");
    esp_camera_fb_return(fb);
    return kTfLiteError;
  }
  const int W = fb->width, H = fb->height;
  const uint8_t* src = fb->buf;
  const int S = (W < H) ? W : H;          // canh hinh vuong
  const int x0 = (W - S) / 2, y0 = (H - S) / 2;

  for (int i = 0; i < out_h; i++) {
    int ys = y0 + i * S / out_h, ye = y0 + (i + 1) * S / out_h;
    if (ye <= ys) ye = ys + 1;
    for (int j = 0; j < out_w; j++) {
      int xs = x0 + j * S / out_w, xe = x0 + (j + 1) * S / out_w;
      if (xe <= xs) xe = xs + 1;
      uint32_t sum = 0;
      for (int y = ys; y < ye; y++) {
        const uint8_t* row = src + y * W;
        for (int x = xs; x < xe; x++) sum += row[x];
      }
      out[i * out_w + j] = (uint8_t)(sum / (uint32_t)((ye - ys) * (xe - xs)));
    }
  }
  esp_camera_fb_return(fb);
  return kTfLiteOk;
#else
  return kTfLiteError;
#endif
}
