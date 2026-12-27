#include <assert.h>
#include <stdio.h>
#include <string.h>

#include "img_rotate.h"

static void check(int n, int ch, int deg) {
  static uint8_t src[96 * 96 * 3], got[96 * 96 * 3];
  const size_t len = (size_t)n * n * ch;
  for (size_t i = 0; i < len; i++) src[i] = (uint8_t)(i * 31 + i / 251);
  memcpy(got, src, len);
  img_rotate_square(got, n, ch, deg);
  for (int y = 0; y < n; y++) {
    for (int x = 0; x < n; x++) {
      int sy = y, sx = x;  /* source pixel shown at (y, x) after a clockwise turn */
      if (deg == 90) { sy = n - 1 - x; sx = y; }
      if (deg == 180) { sy = n - 1 - y; sx = n - 1 - x; }
      if (deg == 270) { sy = x; sx = n - 1 - y; }
      assert(memcmp(got + (y * n + x) * ch, src + (sy * n + sx) * ch, (size_t)ch) == 0);
    }
  }
}

int main(void) {
  static const int SIZES[] = {1, 2, 3, 5, 96}, DEGS[] = {0, 90, 180, 270, 45};
  for (int s = 0; s < 5; s++)
    for (int d = 0; d < 5; d++) {
      check(SIZES[s], 1, DEGS[d]);
      check(SIZES[s], 3, DEGS[d]);
    }
  puts("img_rotate: OK");
  return 0;
}
