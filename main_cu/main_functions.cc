/* Nhom CE340.R11 – sua tu vi du person_detection (esp-tflite-micro 1.4.1), Apache-2.0
 * Thay doi: dung mo hinh nhan dien ky hieu tay cua nhom (model_data.h),
 * in nhan, do tin cay, thoi gian chup anh va thoi gian suy luan moi khung hinh.
 */
#include "main_functions.h"

#include <math.h>
#include <stdio.h>
#include <esp_heap_caps.h>
#include <esp_timer.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "image_provider.h"
#include "model_data.h"   // file xuat tu notebook Colab (MobileNetV1 0.25, 96x96)
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_log.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "esp_main.h"

namespace {
const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input = nullptr;

constexpr int kTensorArenaSize = 600 * 1024;   // dat trong PSRAM, so dung thuc te in ra luc khoi dong
uint8_t* tensor_arena = nullptr;
uint8_t* gray = nullptr;                        // anh xam MODEL_IMG x MODEL_IMG
int8_t qlut[256];                               // bang luong tu hoa pixel -> int8

// Chap nhan 1 ky tu khi cung mot nhan, do tin cay >= 60%, giu on dinh >= 1 giay
constexpr int kMinConfidence = 60;
constexpr int64_t kHoldUs = 1000 * 1000;
int hold_cls = -1;
int64_t hold_start = 0;
bool hold_done = false;
}  // namespace

static void quantize_input(const uint8_t* img) {
  for (int i = 0; i < MODEL_IMG * MODEL_IMG; i++) input->data.int8[i] = qlut[img[i]];
}

// Tra ve lop co diem cao nhat; dien diem phan tram cua top1 va top2
static int top2(int* top1_pct, int* second_cls, int* second_pct) {
  TfLiteTensor* out = interpreter->output(0);
  const float sc = out->params.scale;
  const int zp = out->params.zero_point;
  int b1 = 0, b2 = -1;
  for (int c = 1; c < MODEL_NUM_CLASSES; c++) {
    if (out->data.int8[c] > out->data.int8[b1]) { b2 = b1; b1 = c; }
    else if (b2 < 0 || out->data.int8[c] > out->data.int8[b2]) { b2 = c; }
  }
  if (b2 < 0) b2 = (b1 == 0) ? 1 : 0;
  *top1_pct = (int)lroundf((out->data.int8[b1] - zp) * sc * 100.0f);
  *second_cls = b2;
  *second_pct = (int)lroundf((out->data.int8[b2] - zp) * sc * 100.0f);
  return b1;
}

void setup() {
  model = tflite::GetModel(g_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    MicroPrintf("Model schema %d khac phien ban ho tro %d", model->version(), TFLITE_SCHEMA_VERSION);
    return;
  }

  tensor_arena = (uint8_t*)heap_caps_malloc_prefer(kTensorArenaSize, 2,
                                                  MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT, MALLOC_CAP_8BIT);
  gray = (uint8_t*)heap_caps_malloc(MODEL_IMG * MODEL_IMG, MALLOC_CAP_8BIT);
  if (!tensor_arena || !gray) {
    printf("Khong cap phat duoc bo nho (arena %d byte)\n", kTensorArenaSize);
    return;
  }

  // Cac phep toan mo hinh can (MobileNetV1 tu Keras va CNN nho deu nam trong danh sach nay)
  static tflite::MicroMutableOpResolver<20> resolver;
  resolver.AddConv2D();
  resolver.AddDepthwiseConv2D();
  resolver.AddAveragePool2D();
  resolver.AddMaxPool2D();
  resolver.AddFullyConnected();
  resolver.AddSoftmax();
  resolver.AddReshape();
  resolver.AddMean();
  resolver.AddConcatenation();
  resolver.AddPad();
  resolver.AddQuantize();
  resolver.AddDequantize();
  resolver.AddRelu();
  resolver.AddRelu6();
  resolver.AddAdd();
  resolver.AddMul();
  resolver.AddSub();

  static tflite::MicroInterpreter static_interpreter(model, resolver, tensor_arena, kTensorArenaSize);
  interpreter = &static_interpreter;
  if (interpreter->AllocateTensors() != kTfLiteOk) {
    MicroPrintf("AllocateTensors() failed – xem log phia tren (thieu phep toan hoac thieu bo nho)");
    return;
  }
  input = interpreter->input(0);
  if (input->type != kTfLiteInt8 || input->bytes != (size_t)(MODEL_IMG * MODEL_IMG)) {
    MicroPrintf("Dau vao mo hinh khong phai int8 %dx%dx1", MODEL_IMG, MODEL_IMG);
    return;
  }

  for (int p = 0; p < 256; p++) {
    long q = lroundf(p / MODEL_INPUT_SCALE) + MODEL_INPUT_ZERO_POINT;
    qlut[p] = (int8_t)(q < -128 ? -128 : (q > 127 ? 127 : q));
  }

  printf("\n===== MO HINH KY HIEU TAY =====\n");
  printf("So lop: %d | anh vao: %dx%d xam\n", MODEL_NUM_CLASSES, MODEL_IMG, MODEL_IMG);
  printf("Kich thuoc mo hinh: %u byte (~%u KB)\n", g_model_len, (g_model_len + 512) / 1024);
  printf("RAM cho mo hinh (tensor arena dung thuc te): %u byte (~%u KB)\n",
         (unsigned)interpreter->arena_used_bytes(), (unsigned)((interpreter->arena_used_bytes() + 512) / 1024));
  printf("Heap trong con lai: noi %u byte, PSRAM %u byte\n",
         (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
         (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
  printf("================================\n");

#ifndef CLI_ONLY_INFERENCE
  if (InitCamera() != kTfLiteOk) {
    MicroPrintf("InitCamera failed\n");
    return;
  }
#endif
}

#ifndef CLI_ONLY_INFERENCE
void loop() {
  if (!input) { vTaskDelay(pdMS_TO_TICKS(1000)); return; }   // setup loi

  int64_t t0 = esp_timer_get_time();
  if (GetGrayImage(MODEL_IMG, MODEL_IMG, gray) != kTfLiteOk) {
    MicroPrintf("Image capture failed.");
    vTaskDelay(pdMS_TO_TICKS(100));
    return;
  }
  quantize_input(gray);
  int64_t t1 = esp_timer_get_time();
  if (interpreter->Invoke() != kTfLiteOk) {
    MicroPrintf("Invoke failed.");
    return;
  }
  int64_t t2 = esp_timer_get_time();

  int p1, c2, p2;
  int c1 = top2(&p1, &c2, &p2);
  printf("%-13s %3d%% | %-13s %3d%% | anh %3d ms | suy luan %3d ms\n",
         MODEL_LABELS[c1], p1, MODEL_LABELS[c2], p2, (int)((t1 - t0) / 1000), (int)((t2 - t1) / 1000));

  // Loc on dinh: cung nhan, du tin cay, giu >= 1 giay thi chap nhan mot lan
  if (p1 >= kMinConfidence && c1 == hold_cls) {
    if (!hold_done && t2 - hold_start >= kHoldUs) {
      printf(">>> CHAP NHAN: %s\n", MODEL_LABELS[c1]);
      hold_done = true;
    }
  } else {
    hold_cls = (p1 >= kMinConfidence) ? c1 : -1;
    hold_start = t2;
    hold_done = false;
  }
  vTaskDelay(1);  // tranh watchdog
}
#endif  // CLI_ONLY_INFERENCE

// Dung cho che do CLI (anh tinh): ptr la anh xam 96x96 uint8
void run_inference(void* ptr) {
  if (!input) return;
  quantize_input((const uint8_t*)ptr);
  int64_t t = esp_timer_get_time();
  if (interpreter->Invoke() != kTfLiteOk) { MicroPrintf("Invoke failed."); return; }
  t = esp_timer_get_time() - t;
  int p1, c2, p2;
  int c1 = top2(&p1, &c2, &p2);
  printf("%s %d%% | %s %d%% | suy luan %d ms\n", MODEL_LABELS[c1], p1, MODEL_LABELS[c2], p2, (int)(t / 1000));
}
