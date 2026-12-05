/* Streaming center-square crop + BT.601 grayscale + box-average reducer for JPEG tiles.
 *
 * Produces bit-identical output to the reference full-frame RGB888 -> gray -> center-crop ->
 * box-average loop while avoiding the 230 KB RGB888 PSRAM round trip.
 */
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GRAY_REDUCE_MAX_OUT_W      96
#define GRAY_REDUCE_MAX_OUT_H      96
#define GRAY_REDUCE_STRIP_ROWS     16  /* covers up to 16-row MCU band when S >= out_h */

typedef struct {
  int src_w;
  int src_h;
  int out_w;
  int out_h;
  int crop_x0;
  int crop_y0;
  int crop_s;
  uint8_t *out;

  /* Precomputed bin boundaries (relative to full source image) and bin sizes */
  uint16_t bin_xe[GRAY_REDUCE_MAX_OUT_W];
  uint8_t bin_w[GRAY_REDUCE_MAX_OUT_W];
  uint16_t bin_ye[GRAY_REDUCE_MAX_OUT_H];
  uint8_t bin_h[GRAY_REDUCE_MAX_OUT_H];

  /* Active output-row ring buffer (indexed by out_row % GRAY_REDUCE_STRIP_ROWS) */
  uint16_t strip_sum[GRAY_REDUCE_STRIP_ROWS][GRAY_REDUCE_MAX_OUT_W];
  uint16_t row_px_done[GRAY_REDUCE_STRIP_ROWS];
  int16_t slot_row[GRAY_REDUCE_STRIP_ROWS];
  uint32_t row_flushed_mask[(GRAY_REDUCE_MAX_OUT_H + 31) / 32];

  uint32_t covered_crop_px;
  int rows_flushed;
  int expected_x;
  int expected_y;
  int mcu_w;
  int mcu_h;
  bool error;
} gray_reduce_ctx_t;

/* Initializes streaming reduction context. Returns false if parameters are ineligible for the
 * fast path (caller should fall back to full-frame decode). */
bool gray_reduce_init(gray_reduce_ctx_t *ctx, int src_w, int src_h, int out_w, int out_h, uint8_t *out);

/* Processes one RGB888 tile covering inclusive bounds [left..right] x [top..bottom].
 * Returns false on invalid/out-of-bounds tile or strip overflow (caller must abort decode). */
bool gray_reduce_tile_rgb888(gray_reduce_ctx_t *ctx, const uint8_t *rgb,
                             int left, int top, int right, int bottom);

/* Returns true iff the entire center crop was covered and all output rows were flushed. */
bool gray_reduce_finish(const gray_reduce_ctx_t *ctx);

#ifdef __cplusplus
}
#endif
