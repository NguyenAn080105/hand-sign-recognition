/* Application core: runs the hand sign model on camera frames and turns the predictions
 * into text.
 *
 * The model is MobileNetV1 0.25 (model_data.h, 96x96 grayscale). Three input modes (English
 * letters, Vietnamese Telex, digits) are switched with the BOOT button; the ambiguous pairs
 * V/2, W/6, O/0 and F/9 are resolved by the current mode. Predictions are debounced, feedback
 * beeps play on a MAX98357A speaker, and the text is shown on a web page (see app_io.c).
 *
 * Adapted from the esp-tflite-micro examples (Apache-2.0).
 */
#include "app_core.h"

#include <math.h>
#include <stdio.h>
#include <string.h>
#include "esp_check.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "app_io.h"
#include "app_text.h"
#include "image_provider.h"
#include "model_data.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

namespace {

const char *const TAG = "app_core";

constexpr size_t TENSOR_ARENA_BYTES = 600 * 1024;  // allocated in PSRAM
constexpr size_t WORD_BUF_BYTES = 100;
constexpr int NUM_PAIRS = 4;
constexpr int MAX_OPS = 20;

// A sign is accepted once the same label is held with confidence >= 60% for >= 1 s
constexpr int CONF_MIN_PCT = 60;
constexpr int64_t HOLD_US = 1000 * 1000;

constexpr int64_t STATUS_PERIOD_US = 15 * 1000 * 1000;  // link and heap status interval
constexpr TickType_t RETRY_DELAY_TICKS = pdMS_TO_TICKS(100);

const tflite::Model *s_model = nullptr;
tflite::MicroInterpreter *s_interp = nullptr;
TfLiteTensor *s_input = nullptr;
TfLiteTensor *s_output = nullptr;
uint8_t *s_arena = nullptr;
uint8_t *s_gray = nullptr;  // grayscale frame, MODEL_IMG x MODEL_IMG
int8_t s_qlut[256];         // pixel -> int8 quantization lookup table
bool s_ready = false;       // model is loaded and inference can run

int s_hold_cls = -1;
int64_t s_hold_start = 0;
bool s_hold_done = false;

// Indices of the special classes (looked up by label, -1 if the model lacks them)
int s_idx_none = -1, s_idx_ok = -1, s_idx_del = -1, s_idx_space = -1;
const char *const PAIR_LABELS[NUM_PAIRS][2] = {{"V", "2"}, {"W", "6"}, {"O", "0"}, {"F", "9"}};
int s_pair_idx[NUM_PAIRS][2];
bool s_allowed[TEXT_MODE_COUNT][MODEL_NUM_CLASSES];  // classes accepted in each mode
float s_prob[MODEL_NUM_CLASSES];

unsigned s_accepted = 0;
int64_t s_last_status = 0;
uint32_t s_invoke_failures = 0;

// True for the first occurrence and then every 50th, to keep repeating errors from flooding the log
bool should_log(uint32_t occurrence) { return occurrence == 1 || occurrence % 50 == 0; }

const char *mode_tag(text_mode_t m) {
  switch (m) {
    case TEXT_MODE_EN: return "EN";
    case TEXT_MODE_VI: return "VI";
    case TEXT_MODE_NUM: return "NUM";
    default: return "?";
  }
}

int find_label(const char *name) {
  for (int c = 0; c < MODEL_NUM_CLASSES; c++)
    if (!strcmp(MODEL_LABELS[c], name)) return c;
  return -1;
}

bool is_letter(int c) { return MODEL_LABELS[c][1] == 0 && MODEL_LABELS[c][0] >= 'A' && MODEL_LABELS[c][0] <= 'Z'; }
bool is_digit(int c) { return MODEL_LABELS[c][1] == 0 && MODEL_LABELS[c][0] >= '0' && MODEL_LABELS[c][0] <= '9'; }

void build_tables() {
  s_idx_none = find_label("NONE");
  s_idx_ok = find_label("XAC_NHAN");
  s_idx_del = find_label("XOA");
  s_idx_space = find_label("KHOANG_TRANG");
  if (s_idx_none < 0) ESP_LOGW(TAG, "label NONE not found in model: idle frames cannot be told apart from signs");
  if (s_idx_ok < 0) ESP_LOGW(TAG, "label XAC_NHAN not found in model: confirm sign disabled");
  if (s_idx_del < 0) ESP_LOGW(TAG, "label XOA not found in model: delete sign disabled");
  if (s_idx_space < 0) ESP_LOGW(TAG, "label KHOANG_TRANG not found in model: space sign disabled");

  for (int i = 0; i < NUM_PAIRS; i++) {
    for (int j = 0; j < 2; j++) {
      s_pair_idx[i][j] = find_label(PAIR_LABELS[i][j]);
      if (s_pair_idx[i][j] < 0) {
        ESP_LOGW(TAG, "label %s not found in model: pair %s/%s is not merged by mode",
                 PAIR_LABELS[i][j], PAIR_LABELS[i][0], PAIR_LABELS[i][1]);
      }
    }
  }
  for (int c = 0; c < MODEL_NUM_CLASSES; c++) {
    bool other = !is_letter(c) && !is_digit(c);  // control signs and NONE are always accepted
    s_allowed[TEXT_MODE_EN][c] = other || is_letter(c);
    s_allowed[TEXT_MODE_VI][c] = other || is_letter(c) || !strcmp(MODEL_LABELS[c], "5");  // 5 = dot-below tone mark
    s_allowed[TEXT_MODE_NUM][c] = other || is_digit(c);
  }
  ESP_LOGI(TAG, "label tables built: none=%d confirm=%d delete=%d space=%d",
           s_idx_none, s_idx_ok, s_idx_del, s_idx_space);
}

// Merge the probabilities of ambiguous pairs into the letter (text modes) or the digit
// (number mode), then zero the classes that are not allowed in this mode
void apply_mode(text_mode_t m) {
  for (int i = 0; i < NUM_PAIRS; i++) {
    int L = s_pair_idx[i][0], D = s_pair_idx[i][1];
    if (L < 0 || D < 0) continue;
    if (m == TEXT_MODE_NUM) { s_prob[D] += s_prob[L]; s_prob[L] = 0; }
    else { s_prob[L] += s_prob[D]; s_prob[D] = 0; }
  }
  for (int c = 0; c < MODEL_NUM_CLASSES; c++)
    if (!s_allowed[m][c]) s_prob[c] = 0;
}

void publish(const char *last, int pct) {
  char word[WORD_BUF_BYTES];
  text_current_word(word, sizeof(word));
  app_io_publish(text_committed(), word, text_mode_name(text_get_mode()), last, pct, s_accepted);
}

void log_text(const char *event) {
  char word[WORD_BUF_BYTES];
  text_current_word(word, sizeof(word));
  ESP_LOGI(TAG, "%s | mode=%s | text=\"%s%s\"", event, mode_tag(text_get_mode()), text_committed(), word);
}

void next_mode() {
  text_mode_t m = (text_mode_t)((text_get_mode() + 1) % TEXT_MODE_COUNT);
  text_set_mode(m);
  s_hold_cls = -1;
  s_hold_done = false;
  app_io_sound(SND_MODE, (int)m + 1);  // 1, 2 or 3 beeps
  log_text("mode changed");
}

void do_command(io_cmd_t c) {
  char word[WORD_BUF_BYTES];
  switch (c) {
    case IO_CMD_SPACE:
      text_space();
      app_io_sound(SND_SPACE, 0);
      log_text("web command: space");
      break;
    case IO_CMD_DELETE:
      text_delete();
      app_io_sound(SND_DELETE, 0);
      log_text("web command: delete");
      break;
    case IO_CMD_CONFIRM:
      text_confirm(word, sizeof(word));
      app_io_sound(SND_CONFIRM, 0);
      app_io_say(word);
      log_text("web command: confirm word");
      break;
    case IO_CMD_CLEAR:
      text_reset();
      app_io_sound(SND_DELETE, 0);
      log_text("web command: clear all");
      break;
    case IO_CMD_MODE:
      next_mode();
      break;
    default:
      break;
  }
}

void on_accept(int c) {
  char word[WORD_BUF_BYTES];
  char event[40];
  s_accepted++;
  if (c == s_idx_space) {
    text_space();
    app_io_sound(SND_SPACE, 0);
  } else if (c == s_idx_del) {
    text_delete();
    app_io_sound(SND_DELETE, 0);
  } else if (c == s_idx_ok) {
    text_confirm(word, sizeof(word));
    app_io_sound(SND_CONFIRM, 0);
    app_io_say(word);
  } else {
    text_key(MODEL_LABELS[c][0]);
    app_io_sound(SND_KEY, 0);
    app_io_say(MODEL_LABELS[c]);
  }
  snprintf(event, sizeof(event), "sign accepted: %s", MODEL_LABELS[c]);
  log_text(event);
}

void quantize_input(const uint8_t *img) {
  for (int i = 0; i < MODEL_IMG * MODEL_IMG; i++) s_input->data.int8[i] = s_qlut[img[i]];
}

// Dequantize the int8 outputs to probabilities (0..1)
void read_probs() {
  const float sc = s_output->params.scale;
  const int zp = s_output->params.zero_point;
  for (int c = 0; c < MODEL_NUM_CLASSES; c++) s_prob[c] = (s_output->data.int8[c] - zp) * sc;
}

// Returns the most probable class; fills in the top-1 percentage and the runner-up class and percentage
int top2(int *top1_pct, int *second_cls, int *second_pct) {
  int b1 = 0, b2 = -1;
  for (int c = 1; c < MODEL_NUM_CLASSES; c++) {
    if (s_prob[c] > s_prob[b1]) { b2 = b1; b1 = c; }
    else if (b2 < 0 || s_prob[c] > s_prob[b2]) { b2 = c; }
  }
  if (b2 < 0) b2 = (b1 == 0) ? 1 : 0;
  *top1_pct = (int)lroundf(s_prob[b1] * 100.0f);
  *second_cls = b2;
  *second_pct = (int)lroundf(s_prob[b2] * 100.0f);
  return b1;
}

// Registers one op and fails the enclosing function if the registration is rejected
#define ADD_OP(call)                                       \
  do {                                                     \
    if ((call) != kTfLiteOk) {                             \
      ESP_LOGE(TAG, "op registration failed: %s", #call);  \
      return ESP_FAIL;                                     \
    }                                                      \
  } while (0)

// Ops required by the model (covers Keras MobileNetV1 and small CNNs)
esp_err_t register_ops(tflite::MicroMutableOpResolver<MAX_OPS> &r) {
  ADD_OP(r.AddConv2D());
  ADD_OP(r.AddDepthwiseConv2D());
  ADD_OP(r.AddAveragePool2D());
  ADD_OP(r.AddMaxPool2D());
  ADD_OP(r.AddFullyConnected());
  ADD_OP(r.AddSoftmax());
  ADD_OP(r.AddReshape());
  ADD_OP(r.AddMean());
  ADD_OP(r.AddConcatenation());
  ADD_OP(r.AddPad());
  ADD_OP(r.AddQuantize());
  ADD_OP(r.AddDequantize());
  ADD_OP(r.AddRelu());
  ADD_OP(r.AddRelu6());
  ADD_OP(r.AddAdd());
  ADD_OP(r.AddMul());
  ADD_OP(r.AddSub());
  return ESP_OK;
}

// Loads the model and prepares the interpreter. Any failure here is fatal.
esp_err_t init_model() {
  s_model = tflite::GetModel(g_model);
  ESP_RETURN_ON_FALSE(s_model != nullptr, ESP_FAIL, TAG, "model data is invalid");
  ESP_RETURN_ON_FALSE(s_model->version() == TFLITE_SCHEMA_VERSION, ESP_ERR_INVALID_VERSION, TAG,
                      "model schema version %d does not match supported version %d",
                      (int)s_model->version(), TFLITE_SCHEMA_VERSION);

  s_arena = (uint8_t *)heap_caps_malloc_prefer(TENSOR_ARENA_BYTES, 2, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT,
                                               MALLOC_CAP_8BIT);
  s_gray = (uint8_t *)heap_caps_malloc(MODEL_IMG * MODEL_IMG, MALLOC_CAP_8BIT);
  if (s_arena == nullptr || s_gray == nullptr) {
    ESP_LOGE(TAG, "buffer allocation failed: arena=%u bytes (%s), frame=%d bytes (%s)",
             (unsigned)TENSOR_ARENA_BYTES, s_arena ? "ok" : "FAILED",
             MODEL_IMG * MODEL_IMG, s_gray ? "ok" : "FAILED");
    heap_caps_free(s_arena);
    heap_caps_free(s_gray);
    s_arena = nullptr;
    s_gray = nullptr;
    return ESP_ERR_NO_MEM;
  }
  ESP_LOGI(TAG, "buffers allocated: tensor arena=%u bytes, frame=%d bytes",
           (unsigned)TENSOR_ARENA_BYTES, MODEL_IMG * MODEL_IMG);

  static tflite::MicroMutableOpResolver<MAX_OPS> resolver;
  ESP_RETURN_ON_ERROR(register_ops(resolver), TAG, "failed to register model ops");

  static tflite::MicroInterpreter static_interpreter(s_model, resolver, s_arena, TENSOR_ARENA_BYTES);
  s_interp = &static_interpreter;
  ESP_RETURN_ON_FALSE(s_interp->AllocateTensors() == kTfLiteOk, ESP_ERR_NO_MEM, TAG,
                      "AllocateTensors failed: missing op or tensor arena too small (see TFLM log above)");

  s_input = s_interp->input(0);
  s_output = s_interp->output(0);
  ESP_RETURN_ON_FALSE(s_input != nullptr && s_output != nullptr, ESP_FAIL, TAG,
                      "model has no input or output tensor");
  ESP_RETURN_ON_FALSE(s_input->type == kTfLiteInt8 && s_input->bytes == (size_t)(MODEL_IMG * MODEL_IMG),
                      ESP_ERR_INVALID_SIZE, TAG,
                      "unexpected input tensor: type=%d bytes=%u, expected int8 %dx%dx1",
                      (int)s_input->type, (unsigned)s_input->bytes, MODEL_IMG, MODEL_IMG);
  ESP_RETURN_ON_FALSE(s_output->type == kTfLiteInt8 && s_output->bytes >= (size_t)MODEL_NUM_CLASSES,
                      ESP_ERR_INVALID_SIZE, TAG,
                      "unexpected output tensor: type=%d bytes=%u, expected int8 x %d",
                      (int)s_output->type, (unsigned)s_output->bytes, MODEL_NUM_CLASSES);

  for (int p = 0; p < 256; p++) {
    long q = lroundf(p / MODEL_INPUT_SCALE) + MODEL_INPUT_ZERO_POINT;
    s_qlut[p] = (int8_t)(q < -128 ? -128 : (q > 127 ? 127 : q));
  }

  ESP_LOGI(TAG, "model ready: classes=%d, input=%dx%d gray, size=%u bytes (~%u KB)",
           MODEL_NUM_CLASSES, MODEL_IMG, MODEL_IMG, (unsigned)g_model_len, (unsigned)((g_model_len + 512) / 1024));
  ESP_LOGI(TAG, "tensor arena used=%u bytes (~%u KB)",
           (unsigned)s_interp->arena_used_bytes(), (unsigned)((s_interp->arena_used_bytes() + 512) / 1024));
  ESP_LOGI(TAG, "heap free: internal=%u bytes, psram=%u bytes",
           (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL), (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
  return ESP_OK;
}

}  // namespace

esp_err_t app_init(void) {
  esp_err_t first_err = ESP_OK;

  esp_err_t err = init_model();
  if (err != ESP_OK) {
    ESP_LOGE(TAG, "model initialization failed: %s, inference disabled", esp_err_to_name(err));
    return err;
  }
  build_tables();
  s_ready = true;

  // Camera and I/O are not fatal: the camera is retried by the capture supervisor and the
  // application keeps running without sound or network.
  err = image_provider_init();
  if (err != ESP_OK) {
    ESP_LOGE(TAG, "camera unavailable at startup: %s, capture supervisor will retry", esp_err_to_name(err));
    first_err = err;
  }

  text_reset();
  text_set_mode(TEXT_MODE_VI);
  err = app_io_init();
  if (err != ESP_OK && first_err == ESP_OK) first_err = err;

  app_io_sound(SND_START, 0);
  ESP_LOGI(TAG, "ready: BOOT button switches mode (1 beep EN, 2 beeps VI Telex, 3 beeps NUM), mode=%s",
           mode_tag(text_get_mode()));
  publish("", 0);
  return first_err;
}

void app_loop(void) {
  if (!s_ready) {
    static bool not_ready_logged = false;
    if (!not_ready_logged) {
      ESP_LOGE(TAG, "application is not ready, inference is disabled");
      not_ready_logged = true;
    }
    vTaskDelay(pdMS_TO_TICKS(1000));
    return;
  }

  for (io_cmd_t c; (c = app_io_get_cmd()) != IO_CMD_NONE;) do_command(c);  // commands from the web page
  if (app_io_button_pressed()) next_mode();

  const int64_t t0 = esp_timer_get_time();
  if (image_provider_get_gray(MODEL_IMG, MODEL_IMG, s_gray) != ESP_OK) {
    vTaskDelay(RETRY_DELAY_TICKS);  // the provider logs the failure and supervises the camera
    return;
  }
  quantize_input(s_gray);
  const int64_t t1 = esp_timer_get_time();
  if (s_interp->Invoke() != kTfLiteOk) {
    s_invoke_failures++;
    if (should_log(s_invoke_failures)) {
      ESP_LOGE(TAG, "inference failed (consecutive failures=%u)", (unsigned)s_invoke_failures);
    }
    vTaskDelay(RETRY_DELAY_TICKS);
    return;
  }
  s_invoke_failures = 0;
  const int64_t t2 = esp_timer_get_time();

  read_probs();
  apply_mode(text_get_mode());
  int p1, c2, p2;
  const int c1 = top2(&p1, &c2, &p2);
  ESP_LOGI(TAG, "frame: top1=%s %d%% top2=%s %d%% capture=%d ms infer=%d ms",
           MODEL_LABELS[c1], p1, MODEL_LABELS[c2], p2, (int)((t1 - t0) / 1000), (int)((t2 - t1) / 1000));

  // Debounce: accept a sign once the same label is held with enough confidence for >= 1 s.
  // To type the same letter twice (e.g. AA for Â), lower the hand (NONE) or change sign in between.
  if (p1 >= CONF_MIN_PCT && c1 != s_idx_none && c1 == s_hold_cls) {
    if (!s_hold_done && t2 - s_hold_start >= HOLD_US) {
      s_hold_done = true;
      on_accept(c1);
    }
  } else {
    s_hold_cls = (p1 >= CONF_MIN_PCT && c1 != s_idx_none) ? c1 : -1;
    s_hold_start = t2;
    s_hold_done = false;
  }

  publish(c1 == s_idx_none ? "" : MODEL_LABELS[c1], p1);

  if (t2 - s_last_status > STATUS_PERIOD_US) {  // periodic supervision report
    s_last_status = t2;
    app_io_log_link_status();
    ESP_LOGI(TAG, "status: accepted_signs=%u heap_internal=%u heap_psram=%u",
             s_accepted, (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
             (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
  }
  vTaskDelay(1);  // yield to the idle task (watchdog)
}
