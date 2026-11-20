/* Product I/O (ESP-IDF v5.3).
 *  - MAX98357A speaker over I2S: beeps are played from a dedicated task so they never slow inference.
 *  - BOOT button (GPIO0): switch mode.
 *  - WiFi station joining a hotspot; a web page on port 80 shows the text being typed,
 *    refreshes every 300 ms through /state, and sends its button commands through /cmd.
 */
#include "app_io.h"

#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"
#include "freertos/semphr.h"
#include "esp_log.h"
#include "esp_err.h"
#include "esp_check.h"
#include "esp_event.h"
#include "esp_netif.h"
#include "esp_wifi.h"
#include "nvs_flash.h"
#include "esp_http_server.h"
#include "driver/gpio.h"
#include "driver/i2s_std.h"

static const char *TAG = "app_io";

_Static_assert(sizeof(APP_WIFI_SSID) <= sizeof(((wifi_sta_config_t *)0)->ssid) + 1, "APP_WIFI_SSID is too long");
_Static_assert(sizeof(APP_WIFI_PASS) <= sizeof(((wifi_sta_config_t *)0)->password) + 1, "APP_WIFI_PASS is too long");

/* ================= Speaker ================= */
#define AUDIO_RATE           16000
#define AUDIO_CHUNK          256
#define BEEP_AMP             4000    // amplitude (max 32767), kept low to limit distortion
#define I2S_WRITE_TIMEOUT_MS 1000
#define SND_QUEUE_LEN        8

typedef struct { uint8_t snd; uint8_t arg; } snd_msg_t;
static i2s_chan_handle_t s_tx = NULL;
static QueueHandle_t s_snd_q = NULL;

#define TRY(expr)                    \
  do {                               \
    esp_err_t err_ = (expr);         \
    if (err_ != ESP_OK) return err_; \
  } while (0)

static esp_err_t i2s_write_samples(const int16_t *buf, size_t samples) {
  size_t written = 0;
  return i2s_channel_write(s_tx, buf, samples * sizeof(int16_t), &written, pdMS_TO_TICKS(I2S_WRITE_TIMEOUT_MS));
}

static esp_err_t tone(uint16_t freq, uint16_t ms) {
  const uint32_t half = (freq > 0) ? AUDIO_RATE / (2u * freq) : 0;
  if (half == 0) return ESP_ERR_INVALID_ARG;
  int16_t buf[AUDIO_CHUNK];
  const uint32_t total = (uint32_t)AUDIO_RATE * ms / 1000;
  uint32_t n = 0;
  while (n < total) {
    size_t k = 0;
    for (; k < AUDIO_CHUNK && n < total; k++, n++) buf[k] = ((n / half) & 1) ? BEEP_AMP : -BEEP_AMP;
    TRY(i2s_write_samples(buf, k));
  }
  return ESP_OK;
}

static esp_err_t pause_ms(uint16_t ms) {
  int16_t buf[AUDIO_CHUNK] = {0};
  const uint32_t total = (uint32_t)AUDIO_RATE * ms / 1000;
  uint32_t n = 0;
  while (n < total) {
    size_t k = (total - n) < AUDIO_CHUNK ? (total - n) : AUDIO_CHUNK;
    TRY(i2s_write_samples(buf, k));
    n += k;
  }
  return ESP_OK;
}

static esp_err_t play_sound(const snd_msg_t *m) {
  switch (m->snd) {
    case SND_START:
      TRY(tone(1500, 100));
      TRY(pause_ms(60));
      TRY(tone(2000, 100));
      break;
    case SND_KEY:
      TRY(tone(2000, 70));
      break;
    case SND_SPACE:
      TRY(tone(1200, 70));
      break;
    case SND_DELETE:
      TRY(tone(600, 150));
      break;
    case SND_CONFIRM:
      TRY(tone(1500, 90));
      TRY(pause_ms(40));
      TRY(tone(2500, 120));
      break;
    case SND_MODE:
      for (int i = 0; i < m->arg; i++) {
        TRY(tone(1000, 90));
        TRY(pause_ms(90));
      }
      break;
    default:
      return ESP_ERR_INVALID_ARG;
  }
  return pause_ms(60);  // trailing silence so the tone does not ring
}

static void audio_task(void *arg) {
  snd_msg_t m;
  while (true) {
    if (xQueueReceive(s_snd_q, &m, portMAX_DELAY) != pdTRUE) continue;
    esp_err_t err = play_sound(&m);
    if (err != ESP_OK) {
      ESP_LOGW(TAG, "playback failed: sound=%u err=%s", (unsigned)m.snd, esp_err_to_name(err));
    }
  }
}

static esp_err_t audio_init(void) {
  esp_err_t err;
  i2s_chan_config_t chan_cfg = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_AUTO, I2S_ROLE_MASTER);
  i2s_std_config_t std_cfg = {
      .clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(AUDIO_RATE),
      .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_MONO),
      .gpio_cfg = {
          .mclk = I2S_GPIO_UNUSED,
          .bclk = APP_I2S_BCLK,
          .ws = APP_I2S_WS,
          .dout = APP_I2S_DOUT,
          .din = I2S_GPIO_UNUSED,
          .invert_flags = {.mclk_inv = false, .bclk_inv = false, .ws_inv = false},
      },
  };

  chan_cfg.auto_clear = true;  // play silence when no data is queued
  err = i2s_new_channel(&chan_cfg, &s_tx, NULL);
  if (err != ESP_OK) {
    ESP_LOGE(TAG, "i2s_new_channel failed: %s", esp_err_to_name(err));
    s_tx = NULL;
    return err;
  }
  err = i2s_channel_init_std_mode(s_tx, &std_cfg);
  if (err != ESP_OK) {
    ESP_LOGE(TAG, "i2s_channel_init_std_mode failed: %s", esp_err_to_name(err));
    goto fail_delete;
  }
  err = i2s_channel_enable(s_tx);
  if (err != ESP_OK) {
    ESP_LOGE(TAG, "i2s_channel_enable failed: %s", esp_err_to_name(err));
    goto fail_delete;
  }
  s_snd_q = xQueueCreate(SND_QUEUE_LEN, sizeof(snd_msg_t));
  if (s_snd_q == NULL) {
    ESP_LOGE(TAG, "failed to create sound queue");
    err = ESP_ERR_NO_MEM;
    goto fail_disable;
  }
  if (xTaskCreate(audio_task, "audio", 3072, NULL, 5, NULL) != pdPASS) {
    ESP_LOGE(TAG, "failed to create audio task");
    vQueueDelete(s_snd_q);
    s_snd_q = NULL;
    err = ESP_ERR_NO_MEM;
    goto fail_disable;
  }

  ESP_LOGI(TAG, "speaker initialized: I2S mono %d Hz, BCLK=%d WS=%d DOUT=%d",
           AUDIO_RATE, APP_I2S_BCLK, APP_I2S_WS, APP_I2S_DOUT);
  return ESP_OK;

fail_disable:
  i2s_channel_disable(s_tx);
fail_delete:
  i2s_del_channel(s_tx);
  s_tx = NULL;
  return err;
}

void app_io_sound(io_sound_t s, int arg) {
  if (s_snd_q == NULL) return;  // speaker not available
  snd_msg_t m = {(uint8_t)s, (uint8_t)arg};
  if (xQueueSend(s_snd_q, &m, 0) != pdTRUE) {  // never block the main loop
    ESP_LOGW(TAG, "sound queue full, dropping sound=%d", (int)s);
  }
}

void app_io_say(const char *label) {
  (void)label;  // TODO: play a clip stored in flash for each sign
}

/* ================= BOOT button ================= */
static int s_btn_prev = 1;

static esp_err_t button_init(void) {
  const gpio_config_t cfg = {
      .pin_bit_mask = 1ULL << APP_BUTTON_GPIO,
      .mode = GPIO_MODE_INPUT,
      .pull_up_en = GPIO_PULLUP_ENABLE,
      .pull_down_en = GPIO_PULLDOWN_DISABLE,
      .intr_type = GPIO_INTR_DISABLE,
  };
  ESP_RETURN_ON_ERROR(gpio_config(&cfg), TAG, "gpio_config failed for button GPIO%d", APP_BUTTON_GPIO);
  s_btn_prev = gpio_get_level(APP_BUTTON_GPIO);
  ESP_LOGI(TAG, "button initialized: GPIO%d, active low", APP_BUTTON_GPIO);
  return ESP_OK;
}

bool app_io_button_pressed(void) {
  int now = gpio_get_level(APP_BUTTON_GPIO);
  bool pressed = (s_btn_prev == 1 && now == 0);  // the main loop runs every ~110 ms, so no extra debouncing is needed
  s_btn_prev = now;
  return pressed;
}

/* ================= State shared with the web page ================= */
static SemaphoreHandle_t s_mtx = NULL;
static QueueHandle_t s_cmd_q = NULL;
static char s_ip[20] = "";
static struct {
  char text[400];
  char word[100];
  char mode[24];
  char last[16];
  int pct;
  unsigned accepted;
} s_st;

static void copy_str(char *dst, size_t n, const char *src) {
  if (!src) src = "";
  strncpy(dst, src, n - 1);
  dst[n - 1] = 0;
}

void app_io_publish(const char *text, const char *word, const char *mode,
                    const char *last, int last_pct, unsigned accepted) {
  if (!s_mtx || xSemaphoreTake(s_mtx, 0) != pdTRUE) return;  // the web handler is reading, skip this update
  copy_str(s_st.text, sizeof(s_st.text), text);
  copy_str(s_st.word, sizeof(s_st.word), word);
  copy_str(s_st.mode, sizeof(s_st.mode), mode);
  copy_str(s_st.last, sizeof(s_st.last), last);
  s_st.pct = last_pct;
  s_st.accepted = accepted;
  xSemaphoreGive(s_mtx);
}

io_cmd_t app_io_get_cmd(void) {
  uint8_t c;
  if (s_cmd_q && xQueueReceive(s_cmd_q, &c, 0) == pdTRUE) return (io_cmd_t)c;
  return IO_CMD_NONE;
}

const char *app_io_ip(void) { return s_ip; }

/* ================= Web ================= */
static const char PAGE[] =
"<!doctype html><html lang=\"vi\"><head><meta charset=\"utf-8\">"
"<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
"<title>Nhận diện ký hiệu tay</title><style>"
"body{font-family:Arial,sans-serif;background:#0f1412;color:#e8efe9;margin:0;padding:16px}"
"h3{margin:0 0 12px;color:#7fd1b0}"
"#txt{font-size:34px;line-height:1.35;min-height:96px;background:#1a2320;border-radius:10px;padding:14px;word-wrap:break-word}"
"#w{color:#ffd166;text-decoration:underline}"
".row{display:flex;flex-wrap:wrap;gap:8px;margin:12px 0}"
".tag{background:#24312c;border-radius:8px;padding:8px 12px;font-size:16px}"
"button{font-size:16px;background:#0b6e4f;color:#fff;border:0;border-radius:8px;padding:10px 14px}"
"button.alt{background:#5a3b2a}"
"</style></head><body>"
"<h3>Nhận diện ngôn ngữ ký hiệu tay – ESP32-S3</h3>"
"<div id=\"txt\"><span id=\"t\"></span><span id=\"w\"></span></div>"
"<div class=\"row\"><span class=\"tag\">Chế độ: <b id=\"m\">-</b></span>"
"<span class=\"tag\">Đang thấy: <b id=\"l\">-</b> <span id=\"p\"></span></span>"
"<span class=\"tag\">Đã nhận: <b id=\"n\">0</b> ký hiệu</span></div>"
"<div class=\"row\"><button onclick=\"c('space')\">Cách</button>"
"<button onclick=\"c('del')\">Xoá 1 ký tự</button>"
"<button onclick=\"c('ok')\">Chốt từ</button>"
"<button onclick=\"c('mode')\">Đổi chế độ</button>"
"<button class=\"alt\" onclick=\"c('clear')\">Xoá hết</button></div>"
"<script>"
"const $=i=>document.getElementById(i);"
"function c(x){fetch('/cmd?c='+x)}"
"async function u(){try{const r=await fetch('/state');const s=await r.json();"
"$('t').textContent=s.text;$('w').textContent=s.word;$('m').textContent=s.mode;"
"$('l').textContent=s.last||'-';$('p').textContent=s.last?s.pct+'%':'';$('n').textContent=s.n;}catch(e){}"
"setTimeout(u,300)}u();"
"</script></body></html>";

static void json_str(char *out, size_t n, const char *s) {
  size_t o = 0;
  if (n < 3) return;
  out[o++] = '"';
  for (; *s && o + 3 < n; s++) {
    unsigned char ch = (unsigned char)*s;
    if (ch == '"' || ch == '\\') { out[o++] = '\\'; out[o++] = (char)ch; }
    else if (ch >= 0x20) out[o++] = (char)ch;
  }
  out[o++] = '"';
  out[o] = 0;
}

static esp_err_t index_handler(httpd_req_t *req) {
  esp_err_t err = httpd_resp_set_type(req, "text/html; charset=utf-8");
  if (err == ESP_OK) err = httpd_resp_send(req, PAGE, HTTPD_RESP_USE_STRLEN);
  if (err != ESP_OK) ESP_LOGW(TAG, "GET / failed: %s", esp_err_to_name(err));
  return err;
}

static esp_err_t state_handler(httpd_req_t *req) {
  static char text[820], word[210], buf[1200];
  char mode[24], last[16];
  int pct;
  unsigned n;

  if (xSemaphoreTake(s_mtx, pdMS_TO_TICKS(100)) != pdTRUE) {
    ESP_LOGW(TAG, "GET /state: state mutex timeout");
    return httpd_resp_send_500(req);
  }
  json_str(text, sizeof(text), s_st.text);
  json_str(word, sizeof(word), s_st.word);
  copy_str(mode, sizeof(mode), s_st.mode);
  copy_str(last, sizeof(last), s_st.last);
  pct = s_st.pct;
  n = s_st.accepted;
  xSemaphoreGive(s_mtx);

  int len = snprintf(buf, sizeof(buf), "{\"text\":%s,\"word\":%s,\"mode\":\"%s\",\"last\":\"%s\",\"pct\":%d,\"n\":%u}",
                     text, word, mode, last, pct, n);
  if (len < 0 || (size_t)len >= sizeof(buf)) {
    ESP_LOGW(TAG, "GET /state: JSON truncated (len=%d, buffer=%u)", len, (unsigned)sizeof(buf));
    return httpd_resp_send_500(req);
  }

  esp_err_t err = httpd_resp_set_type(req, "application/json; charset=utf-8");
  if (err == ESP_OK) err = httpd_resp_set_hdr(req, "Cache-Control", "no-store");
  if (err == ESP_OK) err = httpd_resp_send(req, buf, HTTPD_RESP_USE_STRLEN);
  if (err != ESP_OK) ESP_LOGW(TAG, "GET /state failed: %s", esp_err_to_name(err));
  return err;
}

static esp_err_t cmd_handler(httpd_req_t *req) {
  char q[32], v[12];
  uint8_t c = IO_CMD_NONE;
  if (httpd_req_get_url_query_str(req, q, sizeof(q)) == ESP_OK &&
      httpd_query_key_value(q, "c", v, sizeof(v)) == ESP_OK) {
    if (!strcmp(v, "space")) c = IO_CMD_SPACE;
    else if (!strcmp(v, "del")) c = IO_CMD_DELETE;
    else if (!strcmp(v, "ok")) c = IO_CMD_CONFIRM;
    else if (!strcmp(v, "clear")) c = IO_CMD_CLEAR;
    else if (!strcmp(v, "mode")) c = IO_CMD_MODE;
  }
  if (c == IO_CMD_NONE) {
    ESP_LOGW(TAG, "GET /cmd: invalid or missing command");
    httpd_resp_send_404(req);
    return ESP_FAIL;
  }
  if (xQueueSend(s_cmd_q, &c, 0) != pdTRUE) {
    ESP_LOGW(TAG, "GET /cmd: command queue full, dropping command=%u", (unsigned)c);
    return httpd_resp_send_500(req);
  }
  esp_err_t err = httpd_resp_send(req, NULL, 0);
  if (err != ESP_OK) ESP_LOGW(TAG, "GET /cmd failed: %s", esp_err_to_name(err));
  return err;
}

static esp_err_t web_start(void) {
  static const httpd_uri_t uris[] = {
      {.uri = "/", .method = HTTP_GET, .handler = index_handler, .user_ctx = NULL},
      {.uri = "/state", .method = HTTP_GET, .handler = state_handler, .user_ctx = NULL},
      {.uri = "/cmd", .method = HTTP_GET, .handler = cmd_handler, .user_ctx = NULL},
  };
  httpd_handle_t srv = NULL;
  httpd_config_t cfg = HTTPD_DEFAULT_CONFIG();
  cfg.lru_purge_enable = true;  // purge old sockets when the page is reloaded often

  ESP_RETURN_ON_ERROR(httpd_start(&srv, &cfg), TAG, "httpd_start failed");
  for (size_t i = 0; i < sizeof(uris) / sizeof(uris[0]); i++) {
    esp_err_t err = httpd_register_uri_handler(srv, &uris[i]);
    if (err != ESP_OK) {
      ESP_LOGE(TAG, "failed to register handler %s: %s", uris[i].uri, esp_err_to_name(err));
      httpd_stop(srv);
      return err;
    }
  }
  ESP_LOGI(TAG, "web server started: port=%d, endpoints=%u", cfg.server_port,
           (unsigned)(sizeof(uris) / sizeof(uris[0])));
  return ESP_OK;
}

/* ================= WiFi ================= */
static volatile bool s_wifi_ready = false;      // WiFi driver started
static volatile bool s_wifi_connected = false;  // station has an IP address
static volatile uint32_t s_wifi_attempts = 0;   // failed attempts since the last successful connection

static void wifi_connect_checked(void) {
  esp_err_t err = esp_wifi_connect();
  if (err != ESP_OK) ESP_LOGE(TAG, "esp_wifi_connect failed: %s", esp_err_to_name(err));
}

static void wifi_event(void *arg, esp_event_base_t base, int32_t id, void *data) {
  if (base == WIFI_EVENT && id == WIFI_EVENT_STA_START) {
    wifi_connect_checked();
  } else if (base == WIFI_EVENT && id == WIFI_EVENT_STA_DISCONNECTED) {
    const wifi_event_sta_disconnected_t *e = (const wifi_event_sta_disconnected_t *)data;
    const bool was_connected = s_wifi_connected;
    s_wifi_connected = false;
    s_ip[0] = 0;
    s_wifi_attempts++;
    if (was_connected) {
      ESP_LOGW(TAG, "wifi link lost: ssid='%s' reason=%d, reconnecting", APP_WIFI_SSID, e->reason);
    } else if (s_wifi_attempts == 1 || s_wifi_attempts % 10 == 0) {
      ESP_LOGW(TAG, "wifi connect failed: ssid='%s' reason=%d attempts=%u",
               APP_WIFI_SSID, e->reason, (unsigned)s_wifi_attempts);
    }
    wifi_connect_checked();  // keep trying; inference keeps running meanwhile
  } else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
    const ip_event_got_ip_t *e = (const ip_event_got_ip_t *)data;
    snprintf(s_ip, sizeof(s_ip), IPSTR, IP2STR(&e->ip_info.ip));
    s_wifi_connected = true;
    s_wifi_attempts = 0;
    ESP_LOGI(TAG, "wifi connected: ssid='%s' ip=%s, web UI at http://%s", APP_WIFI_SSID, s_ip, s_ip);
  }
}

static esp_err_t wifi_init(void) {
  esp_err_t err = nvs_flash_init();
  if (err == ESP_ERR_NVS_NO_FREE_PAGES || err == ESP_ERR_NVS_NEW_VERSION_FOUND) {
    ESP_LOGW(TAG, "NVS partition must be erased (%s)", esp_err_to_name(err));
    ESP_RETURN_ON_ERROR(nvs_flash_erase(), TAG, "nvs_flash_erase failed");
    err = nvs_flash_init();
  }
  ESP_RETURN_ON_ERROR(err, TAG, "nvs_flash_init failed");
  ESP_RETURN_ON_ERROR(esp_netif_init(), TAG, "esp_netif_init failed");
  err = esp_event_loop_create_default();
  if (err != ESP_OK && err != ESP_ERR_INVALID_STATE) {  // INVALID_STATE: loop already exists
    ESP_LOGE(TAG, "esp_event_loop_create_default failed: %s", esp_err_to_name(err));
    return err;
  }
  ESP_RETURN_ON_FALSE(esp_netif_create_default_wifi_sta() != NULL, ESP_FAIL, TAG,
                      "failed to create default WiFi station netif");

  wifi_init_config_t init_cfg = WIFI_INIT_CONFIG_DEFAULT();
  ESP_RETURN_ON_ERROR(esp_wifi_init(&init_cfg), TAG, "esp_wifi_init failed");
  ESP_RETURN_ON_ERROR(esp_event_handler_register(WIFI_EVENT, ESP_EVENT_ANY_ID, wifi_event, NULL), TAG,
                      "failed to register WiFi event handler");
  ESP_RETURN_ON_ERROR(esp_event_handler_register(IP_EVENT, IP_EVENT_STA_GOT_IP, wifi_event, NULL), TAG,
                      "failed to register IP event handler");

  wifi_config_t wc;
  memset(&wc, 0, sizeof(wc));
  strncpy((char *)wc.sta.ssid, APP_WIFI_SSID, sizeof(wc.sta.ssid) - 1);
  strncpy((char *)wc.sta.password, APP_WIFI_PASS, sizeof(wc.sta.password) - 1);
  ESP_RETURN_ON_ERROR(esp_wifi_set_mode(WIFI_MODE_STA), TAG, "esp_wifi_set_mode failed");
  ESP_RETURN_ON_ERROR(esp_wifi_set_config(WIFI_IF_STA, &wc), TAG, "esp_wifi_set_config failed");
  ESP_RETURN_ON_ERROR(esp_wifi_start(), TAG, "esp_wifi_start failed");
  ESP_RETURN_ON_ERROR(esp_wifi_set_max_tx_power(APP_WIFI_TXPWR), TAG, "esp_wifi_set_max_tx_power failed");

  s_wifi_ready = true;
  ESP_LOGI(TAG, "wifi started: station mode, connecting to ssid='%s', tx_power=%d (0.25 dBm)",
           APP_WIFI_SSID, APP_WIFI_TXPWR);
  return ESP_OK;
}

bool app_io_wifi_connected(void) { return s_wifi_connected; }

void app_io_log_link_status(void) {
  if (!s_wifi_ready) {
    ESP_LOGW(TAG, "wifi unavailable: initialization failed");
    return;
  }
  if (!s_wifi_connected) {
    ESP_LOGW(TAG, "wifi link down: ssid='%s' attempts=%u", APP_WIFI_SSID, (unsigned)s_wifi_attempts);
    return;
  }
  wifi_ap_record_t ap;
  esp_err_t err = esp_wifi_sta_get_ap_info(&ap);
  if (err != ESP_OK) {
    ESP_LOGW(TAG, "wifi link up (ip=%s) but AP info unavailable: %s", s_ip, esp_err_to_name(err));
    return;
  }
  ESP_LOGI(TAG, "wifi link up: ssid='%s' rssi=%d dBm ip=%s, web UI at http://%s",
           (const char *)ap.ssid, ap.rssi, s_ip, s_ip);
}

/* ================= Init ================= */
esp_err_t app_io_init(void) {
  esp_err_t first_err = ESP_OK;
  esp_err_t err;

  s_mtx = xSemaphoreCreateMutex();
  s_cmd_q = xQueueCreate(8, sizeof(uint8_t));
  if (s_mtx == NULL || s_cmd_q == NULL) {
    ESP_LOGE(TAG, "failed to create state mutex or command queue");
    return ESP_ERR_NO_MEM;
  }

  err = button_init();
  if (err != ESP_OK && first_err == ESP_OK) first_err = err;

  err = audio_init();
  if (err != ESP_OK) {
    ESP_LOGW(TAG, "continuing without sound");
    if (first_err == ESP_OK) first_err = err;
  }

  err = wifi_init();
  if (err == ESP_OK) err = web_start();
  if (err != ESP_OK) {
    ESP_LOGW(TAG, "continuing without network");
    if (first_err == ESP_OK) first_err = err;
  }

  if (first_err == ESP_OK) {
    ESP_LOGI(TAG, "I/O initialized: button, speaker, wifi, web server");
  } else {
    ESP_LOGW(TAG, "I/O initialized with errors, first error: %s", esp_err_to_name(first_err));
  }
  return first_err;
}
