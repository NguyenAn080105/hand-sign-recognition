/* In-place quarter-turn rotation of a square image (pure C, host-tested in test_host). */
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Rotates the n x n image with ch interleaved bytes per pixel clockwise by deg (0, 90, 180 or 270;
 * any other value leaves the image unchanged). */
void img_rotate_square(uint8_t *img, int n, int ch, int deg);

#ifdef __cplusplus
}
#endif
