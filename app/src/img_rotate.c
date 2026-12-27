/* In-place quarter-turn rotation of a square image (see img_rotate.h). */
#include "img_rotate.h"

#include <stddef.h>

void img_rotate_square(uint8_t *img, int n, int ch, int deg) {
  if (img == NULL || n <= 1 || ch <= 0 || (deg != 90 && deg != 180 && deg != 270)) return;
  /* Each pixel (y, x) of the top-left quadrant belongs to a cycle of 4 pixels, listed clockwise. */
  for (int y = 0; y < n / 2; y++) {
    for (int x = 0; x < (n + 1) / 2; x++) {
      uint8_t *a = img + ((size_t)y * n + x) * ch;
      uint8_t *b = img + ((size_t)x * n + (n - 1 - y)) * ch;
      uint8_t *c = img + ((size_t)(n - 1 - y) * n + (n - 1 - x)) * ch;
      uint8_t *d = img + ((size_t)(n - 1 - x) * n + y) * ch;
      for (int k = 0; k < ch; k++) {
        const uint8_t va = a[k], vb = b[k], vc = c[k], vd = d[k];
        if (deg == 90) {
          b[k] = va; c[k] = vb; d[k] = vc; a[k] = vd;
        } else if (deg == 180) {
          c[k] = va; d[k] = vb; a[k] = vc; b[k] = vd;
        } else {
          d[k] = va; a[k] = vb; b[k] = vc; c[k] = vd;
        }
      }
    }
  }
}
