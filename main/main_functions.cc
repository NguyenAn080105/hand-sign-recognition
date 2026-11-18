/* Nhom CE340.R11 – sua tu vi du person_detection (esp-tflite-micro 1.4.1), Apache-2.0
 * Thay doi: dung mo hinh nhan dien ky hieu tay cua nhom (model_data.h),
 * in nhan, do tin cay, thoi gian chup anh va thoi gian suy luan moi khung hinh.
 * Ban san pham: 3 che do (Chu Anh, Chu Viet Telex, So) doi bang nut BOOT; cap trung hinh
 * V/2, W/6, O/0, F/9 chon theo che do; loc on dinh; ghep chuoi bang 3 ky hieu dieu khien;
 * bip qua loa MAX98357A; trang web hien chuoi (app_io.c).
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
#include <string.h>
#include "app_text.h"
#include "app_io.h"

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

// Chi so cac lop dac biet (tim theo ten nhan, -1 neu mo hinh khong co lop do)
int idx_none = -1, idx_ok = -1, idx_del = -1, idx_space = -1;
constexpr int kPairs = 4;
const char* const kPairName[kPairs][2] = {{"V", "2"}, {"W", "6"}, {"O", "0"}, {"F", "9"}};
int pair_idx[kPairs][2];
bool allowed[TEXT_MODE_COUNT][MODEL_NUM_CLASSES];   // lop nao duoc nhan o tung che do
float prob[MODEL_NUM_CLASSES];
unsigned accepted_count = 0;
int64_t last_ip_print = 0;
}  // namespace

static int find_label(const char* name) {
  for (int c = 0; c < MODEL_NUM_CLASSES; c++)
    if (!strcmp(MODEL_LABELS[c], name)) return c;
  return -1;
}

static bool is_letter(int c) { return MODEL_LABELS[c][1] == 0 && MODEL_LABELS[c][0] >= 'A' && MODEL_LABELS[c][0] <= 'Z'; }
static bool is_digit(int c) { return MODEL_LABELS[c][1] == 0 && MODEL_LABELS[c][0] >= '0' && MODEL_LABELS[c][0] <= '9'; }

static void build_tables() {
  idx_none = find_label("NONE");
  idx_ok = find_label("XAC_NHAN");
  idx_del = find_label("XOA");
  idx_space = find_label("KHOANG_TRANG");
  for (int i = 0; i < kPairs; i++)
    for (int j = 0; j < 2; j++) pair_idx[i][j] = find_label(kPairName[i][j]);
  for (int c = 0; c < MODEL_NUM_CLASSES; c++) {
    bool other = !is_letter(c) && !is_digit(c);           // dieu khien, NONE: luon nhan
    allowed[TEXT_MODE_EN][c] = other || is_letter(c);
    allowed[TEXT_MODE_VI][c] = other || is_letter(c) || !strcmp(MODEL_LABELS[c], "5");   // 5 = dau nang
    allowed[TEXT_MODE_NUM][c] = other || is_digit(c);
  }
}

// Gop xac suat cap trung hinh vao chu (che do chu) hoac so (che do so), bo lop khong dung o che do nay
static void apply_mode(text_mode_t m) {
  for (int i = 0; i < kPairs; i++) {
    int L = pair_idx[i][0], D = pair_idx[i][1];
    if (L < 0 || D < 0) continue;
    if (m == TEXT_MODE_NUM) { prob[D] += prob[L]; prob[L] = 0; }
    else { prob[L] += prob[D]; prob[D] = 0; }
  }
  for (int c = 0; c < MODEL_NUM_CLASSES; c++)
    if (!allowed[m][c]) prob[c] = 0;
}

static void publish(const char* last, int pct) {
  static char word[100];
  text_current_word(word, sizeof(word));
  app_io_publish(text_committed(), word, text_mode_name(text_get_mode()), last, pct, accepted_count);
}

static void print_text(const char* why) {
  static char word[100];
  text_current_word(word, sizeof(word));
  printf(">>> %s | Che do: %s | Chuoi: \"%s%s\"\n", why, text_mode_name(text_get_mode()), text_committed(), word);
}

static void next_mode() {
  text_mode_t m = (text_mode_t)((text_get_mode() + 1) % TEXT_MODE_COUNT);
  text_set_mode(m);
  hold_cls = -1; hold_done = false;
  app_io_sound(SND_MODE, (int)m + 1);   // 1, 2, 3 tieng bip
  print_text("DOI CHE DO");
}

static void do_command(io_cmd_t c) {
  static char word[100];
  switch (c) {
    case IO_CMD_SPACE: text_space(); app_io_sound(SND_SPACE, 0); print_text("WEB: CACH"); break;
    case IO_CMD_DELETE: text_delete(); app_io_sound(SND_DELETE, 0); print_text("WEB: XOA"); break;
    case IO_CMD_CONFIRM: text_confirm(word, sizeof(word)); app_io_sound(SND_CONFIRM, 0); app_io_say(word); print_text("WEB: CHOT TU"); break;
    case IO_CMD_CLEAR: text_reset(); app_io_sound(SND_DELETE, 0); print_text("WEB: XOA HET"); break;
    case IO_CMD_MODE: next_mode(); break;
    default: break;
  }
}

// Xu ly 1 ky hieu vua duoc chap nhan
static void on_accept(int c) {
  static char word[100];
  accepted_count++;
  if (c == idx_space) { text_space(); app_io_sound(SND_SPACE, 0); }
  else if (c == idx_del) { text_delete(); app_io_sound(SND_DELETE, 0); }
  else if (c == idx_ok) { text_confirm(word, sizeof(word)); app_io_sound(SND_CONFIRM, 0); app_io_say(word); }
  else { text_key(MODEL_LABELS[c][0]); app_io_sound(SND_KEY, 0); app_io_say(MODEL_LABELS[c]); }
  static char why[40];
  snprintf(why, sizeof(why), "CHAP NHAN: %s", MODEL_LABELS[c]);
  print_text(why);
}

static void quantize_input(const uint8_t* img) {
  for (int i = 0; i < MODEL_IMG * MODEL_IMG; i++) input->data.int8[i] = qlut[img[i]];
}

// Doi diem int8 cua dau ra sang xac suat 0..1
static void read_probs() {
  TfLiteTensor* out = interpreter->output(0);
  const float sc = out->params.scale;
  const int zp = out->params.zero_point;
  for (int c = 0; c < MODEL_NUM_CLASSES; c++) prob[c] = (out->data.int8[c] - zp) * sc;
}

// Tra ve lop co xac suat cao nhat; dien phan tram cua top1 va top2
static int top2(int* top1_pct, int* second_cls, int* second_pct) {
  int b1 = 0, b2 = -1;
  for (int c = 1; c < MODEL_NUM_CLASSES; c++) {
    if (prob[c] > prob[b1]) { b2 = b1; b1 = c; }
    else if (b2 < 0 || prob[c] > prob[b2]) { b2 = c; }
  }
  if (b2 < 0) b2 = (b1 == 0) ? 1 : 0;
  *top1_pct = (int)lroundf(prob[b1] * 100.0f);
  *second_cls = b2;
  *second_pct = (int)lroundf(prob[b2] * 100.0f);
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

  build_tables();

#ifndef CLI_ONLY_INFERENCE
  if (InitCamera() != kTfLiteOk) {
    MicroPrintf("InitCamera failed\n");
    return;
  }
  text_reset();
  text_set_mode(TEXT_MODE_VI);
  app_io_init();
  app_io_sound(SND_START, 0);
  printf("Nut BOOT: doi che do (1 bip Chu Anh, 2 bip Chu Viet Telex, 3 bip So). Dang o: %s\n",
         text_mode_name(text_get_mode()));
  publish("", 0);
#endif
}

#ifndef CLI_ONLY_INFERENCE
void loop() {
  if (!input) { vTaskDelay(pdMS_TO_TICKS(1000)); return; }   // setup loi

  for (io_cmd_t c; (c = app_io_get_cmd()) != IO_CMD_NONE;) do_command(c);   // lenh tu trang web
  if (app_io_button_pressed()) next_mode();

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

  read_probs();
  apply_mode(text_get_mode());
  int p1, c2, p2;
  int c1 = top2(&p1, &c2, &p2);
  printf("%-13s %3d%% | %-13s %3d%% | anh %3d ms | suy luan %3d ms\n",
         MODEL_LABELS[c1], p1, MODEL_LABELS[c2], p2, (int)((t1 - t0) / 1000), (int)((t2 - t1) / 1000));

  // Loc on dinh: cung nhan, du tin cay, giu >= 1 giay thi chap nhan mot lan.
  // Muon go 2 ky tu giong nhau (vd AA de ra Â) thi ha tay (NONE) hoac doi ky hieu giua 2 lan.
  if (p1 >= kMinConfidence && c1 != idx_none && c1 == hold_cls) {
    if (!hold_done && t2 - hold_start >= kHoldUs) {
      hold_done = true;
      on_accept(c1);
    }
  } else {
    hold_cls = (p1 >= kMinConfidence && c1 != idx_none) ? c1 : -1;
    hold_start = t2;
    hold_done = false;
  }

  publish(c1 == idx_none ? "" : MODEL_LABELS[c1], p1);
  if (t2 - last_ip_print > 15 * 1000 * 1000) {   // 15 giay nhac lai dia chi web mot lan
    last_ip_print = t2;
    if (app_io_ip()[0]) printf(">>> WEB: http://%s\n", app_io_ip());
    else printf(">>> WEB: dang ket noi hotspot '%s'...\n", APP_WIFI_SSID);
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
  read_probs();
  int p1, c2, p2;
  int c1 = top2(&p1, &c2, &p2);
  printf("%s %d%% | %s %d%% | suy luan %d ms\n", MODEL_LABELS[c1], p1, MODEL_LABELS[c2], p2, (int)(t / 1000));
}
