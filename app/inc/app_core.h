/* Application core: model inference, sign debouncing, text assembly and status reporting. */
#pragma once

#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

// Loads the model, allocates buffers, then brings up the camera and I/O.
// Model or memory failures are fatal: the error is returned and app_loop() stays idle.
// Camera or I/O failures are not fatal: they are logged, the rest is still started, and the
// first such error is returned once initialization completes.
esp_err_t app_init(void);

// One iteration of the main loop: handle commands, capture, infer, debounce and publish.
// Call repeatedly from the application task.
void app_loop(void);

#ifdef __cplusplus
}
#endif
