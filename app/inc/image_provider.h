/* Nhom CE340.R11 – sua tu vi du person_detection (esp-tflite-micro 1.4.1), Apache-2.0 */
#ifndef TENSORFLOW_LITE_MICRO_EXAMPLES_PERSON_DETECTION_IMAGE_PROVIDER_H_
#define TENSORFLOW_LITE_MICRO_EXAMPLES_PERSON_DETECTION_IMAGE_PROVIDER_H_

#include <stdint.h>
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/micro/micro_log.h"

#ifndef CONFIG_PERSON_DETECTION_STATIC
void image_provider_get_display_buf(uint16_t **buf, uint32_t *w, uint32_t *h);
TfLiteStatus InitCamera();
// Lay 1 khung anh xam tu camera, cat hinh vuong o giua, thu ve out_w x out_h (gia tri 0..255)
TfLiteStatus GetGrayImage(int out_w, int out_h, uint8_t* out);
#endif /* CONFIG_PERSON_DETECTION_STATIC */

#endif  // TENSORFLOW_LITE_MICRO_EXAMPLES_PERSON_DETECTION_IMAGE_PROVIDER_H_
