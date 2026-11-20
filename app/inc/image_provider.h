/* Camera frame provider: grabs a grayscale frame, center-crops it to a square and resizes it
 * to the model input size.
 */
#pragma once

#include <stdint.h>
#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

esp_err_t image_provider_init(void);

// Captures one frame and writes an out_w x out_h grayscale image (values 0..255) to out.
// Consecutive capture failures are supervised: after a few, the camera is reinitialized.
esp_err_t image_provider_get_gray(int out_w, int out_h, uint8_t *out);

#ifdef __cplusplus
}
#endif
