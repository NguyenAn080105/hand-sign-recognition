/* Nhom CE340.R11 – vao/ra cua san pham (ESP-IDF v5.3).
 *  - Loa MAX98357A qua I2S: tieng bip chay trong task rieng, khong lam cham suy luan.
 *  - Nut BOOT (GPIO0): doi che do.
 *  - WiFi STA vao hotspot laptop; trang web o cong 80 hien chuoi dang ghep,
 *    tu cap nhat moi 300 ms qua /state; cac nut tren web gui lenh qua /cmd.
 */
#include "app_io.h"

#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"
#include "freertos/semphr.h"
#include "esp_log.h"
#include "esp_err.h"
#include "esp_event.h"
#include "esp_netif.h"
#include "esp_wifi.h"
#include "nvs_flash.h"
#include "esp_http_server.h"
#include "driver/gpio.h"
#include "driver/i2s_std.h"

static const char *TAG = "app_io";

/* ================= Loa ================= */
#define AUDIO_RATE 16000
#define BEEP_AMP   4000          // bien do (toi da 32767), de thap cho do ton dien

typedef struct { uint8_t snd; uint8_t arg; } snd_msg_t;
static i2s_chan_handle_t s_tx = NULL;
static QueueHandle_t s_snd_q = NULL;

static void tone(uint16_t freq, uint16_t ms) {
  int16_t buf[256];
  const uint32_t total = (uint32_t)AUDIO_RATE * ms / 1000;
  const uint32_t half = AUDIO_RATE / (2 * freq);
  uint32_t n = 0;
  size_t wr;
  while (n < total) {
    size_t k = 0;
    for (; k < 256 && n < total; k++, n++) buf[k] = ((n / half) & 1) ? BEEP_AMP : -BEEP_AMP;
    i2s_channel_write(s_tx, buf, k * sizeof(int16_t), &wr, portMAX_DELAY);
  }
}

static void pause_ms(uint16_t ms) {
  int16_t buf[256] = {0};
  uint32_t total = (uint32_t)AUDIO_RATE * ms / 1000, n = 0;
  size_t wr;
  while (n < total) {
    size_t k = (total - n) < 256 ? (total - n) : 256;
    i2s_channel_write(s_tx, buf, k * sizeof(int16_t), &wr, portMAX_DELAY);
    n += k;
  }
}

static void audio_task(void *arg) {
  snd_msg_t m;
  while (true) {
    if (xQueueReceive(s_snd_q, &m, portMAX_DELAY) != pdTRUE) continue;
    switch (m.snd) {
      case SND_START:   tone(1500, 100); pause_ms(60); tone(2000, 100); break;
      case SND_KEY:     tone(2000, 70); break;
      case SND_SPACE:   tone(1200, 70); break;
      case SND_DELETE:  tone(600, 150); break;
      case SND_CONFIRM: tone(1500, 90); pause_ms(40); tone(2500, 120); break;
      case SND_MODE:
        for (int i = 0; i < m.arg; i++) { tone(1000, 90); pause_ms(90); }
        break;
    }
    pause_ms(60);   // day im lang de het tieng re
  }
}

static void audio_init(void) {
  i2s_chan_config_t chan_cfg = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_AUTO, I2S_ROLE_MASTER);
  chan_cfg.auto_clear = true;   // het du lieu thi tu phat im lang
  if (i2s_new_channel(&chan_cfg, &s_tx, NULL) != ESP_OK) { s_tx = NULL; return; }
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
  if (i2s_channel_init_std_mode(s_tx, &std_cfg) != ESP_OK || i2s_channel_enable(s_tx) != ESP_OK) {
    i2s_del_channel(s_tx);
    s_tx = NULL;
    return;
  }
  s_snd_q = xQueueCreate(8, sizeof(snd_msg_t));
  xTaskCreate(audio_task, "audio", 3072, NULL, 5, NULL);
}

void app_io_sound(io_sound_t s, int arg) {
  if (!s_snd_q) return;
  snd_msg_t m = {(uint8_t)s, (uint8_t)arg};
  xQueueSend(s_snd_q, &m, 0);   // hang doi day thi bo, khong chan vong lap
}

void app_io_say(const char *label) {
  (void)label;   // TODO giai doan sau: phat doan am thanh luu trong flash cho tung ky tu
}

/* ================= Nut BOOT ================= */
static int s_btn_prev = 1;

static void button_init(void) {
  gpio_config_t c = {
      .pin_bit_mask = 1ULL << APP_BUTTON_GPIO,
      .mode = GPIO_MODE_INPUT,
      .pull_up_en = GPIO_PULLUP_ENABLE,
      .pull_down_en = GPIO_PULLDOWN_DISABLE,
      .intr_type = GPIO_INTR_DISABLE,
  };
  gpio_config(&c);
}

int app_io_button_pressed(void) {
  int now = gpio_get_level(APP_BUTTON_GPIO);
  int pressed = (s_btn_prev == 1 && now == 0);   // vong lap ~110 ms nen khong can chong rung them
  s_btn_prev = now;
  return pressed;
}

/* ================= Trang thai cho web ================= */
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
  if (!s_mtx || xSemaphoreTake(s_mtx, 0) != pdTRUE) return;   // web dang doc thi bo qua lan nay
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
  httpd_resp_set_type(req, "text/html; charset=utf-8");
  return httpd_resp_send(req, PAGE, HTTPD_RESP_USE_STRLEN);
}

static esp_err_t state_handler(httpd_req_t *req) {
  static char text[820], word[210], buf[1200];
  char mode[24], last[16];
  int pct;
  unsigned n;
  xSemaphoreTake(s_mtx, portMAX_DELAY);
  json_str(text, sizeof(text), s_st.text);
  json_str(word, sizeof(word), s_st.word);
  copy_str(mode, sizeof(mode), s_st.mode);
  copy_str(last, sizeof(last), s_st.last);
  pct = s_st.pct;
  n = s_st.accepted;
  xSemaphoreGive(s_mtx);
  snprintf(buf, sizeof(buf), "{\"text\":%s,\"word\":%s,\"mode\":\"%s\",\"last\":\"%s\",\"pct\":%d,\"n\":%u}",
           text, word, mode, last, pct, n);
  httpd_resp_set_type(req, "application/json; charset=utf-8");
  httpd_resp_set_hdr(req, "Cache-Control", "no-store");
  return httpd_resp_send(req, buf, HTTPD_RESP_USE_STRLEN);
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
  if (c == IO_CMD_NONE) { httpd_resp_send_404(req); return ESP_FAIL; }
  xQueueSend(s_cmd_q, &c, 0);
  return httpd_resp_send(req, NULL, 0);
}

static void web_start(void) {
  httpd_handle_t srv = NULL;
  httpd_config_t cfg = HTTPD_DEFAULT_CONFIG();
  cfg.lru_purge_enable = true;   // tu don socket cu khi tai lai trang nhieu lan
  if (httpd_start(&srv, &cfg) != ESP_OK) { ESP_LOGE(TAG, "Khong bat duoc web server"); return; }
  httpd_uri_t u1 = {.uri = "/", .method = HTTP_GET, .handler = index_handler, .user_ctx = NULL};
  httpd_uri_t u2 = {.uri = "/state", .method = HTTP_GET, .handler = state_handler, .user_ctx = NULL};
  httpd_uri_t u3 = {.uri = "/cmd", .method = HTTP_GET, .handler = cmd_handler, .user_ctx = NULL};
  httpd_register_uri_handler(srv, &u1);
  httpd_register_uri_handler(srv, &u2);
  httpd_register_uri_handler(srv, &u3);
}

/* ================= WiFi ================= */
static void wifi_event(void *arg, esp_event_base_t base, int32_t id, void *data) {
  if (base == WIFI_EVENT && id == WIFI_EVENT_STA_START) {
    esp_wifi_connect();
  } else if (base == WIFI_EVENT && id == WIFI_EVENT_STA_DISCONNECTED) {
    s_ip[0] = 0;
    esp_wifi_connect();   // mat hotspot thi tu ket noi lai; suy luan van chay binh thuong
  } else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
    ip_event_got_ip_t *e = (ip_event_got_ip_t *)data;
    snprintf(s_ip, sizeof(s_ip), IPSTR, IP2STR(&e->ip_info.ip));
    printf(">>> WEB: mo http://%s tren dien thoai/laptop cung hotspot '%s'\n", s_ip, APP_WIFI_SSID);
  }
}

static void wifi_init(void) {
  esp_err_t r = nvs_flash_init();
  if (r == ESP_ERR_NVS_NO_FREE_PAGES || r == ESP_ERR_NVS_NEW_VERSION_FOUND) {
    nvs_flash_erase();
    r = nvs_flash_init();
  }
  if (r != ESP_OK || esp_netif_init() != ESP_OK) { ESP_LOGE(TAG, "Khoi tao NVS/netif loi"); return; }
  r = esp_event_loop_create_default();
  if (r != ESP_OK && r != ESP_ERR_INVALID_STATE) { ESP_LOGE(TAG, "Khoi tao event loop loi"); return; }
  esp_netif_create_default_wifi_sta();
  wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
  if (esp_wifi_init(&cfg) != ESP_OK) { ESP_LOGE(TAG, "Khoi tao WiFi loi"); return; }
  esp_event_handler_register(WIFI_EVENT, ESP_EVENT_ANY_ID, wifi_event, NULL);
  esp_event_handler_register(IP_EVENT, IP_EVENT_STA_GOT_IP, wifi_event, NULL);
  wifi_config_t wc;
  memset(&wc, 0, sizeof(wc));
  strncpy((char *)wc.sta.ssid, APP_WIFI_SSID, sizeof(wc.sta.ssid) - 1);
  strncpy((char *)wc.sta.password, APP_WIFI_PASS, sizeof(wc.sta.password) - 1);
  esp_wifi_set_mode(WIFI_MODE_STA);
  esp_wifi_set_config(WIFI_IF_STA, &wc);
  if (esp_wifi_start() != ESP_OK) { ESP_LOGE(TAG, "Bat WiFi loi"); return; }
  esp_wifi_set_max_tx_power(APP_WIFI_TXPWR);
  web_start();
}

void app_io_init(void) {
  s_mtx = xSemaphoreCreateMutex();
  s_cmd_q = xQueueCreate(8, sizeof(uint8_t));
  button_init();
  audio_init();
  if (!s_tx) printf("CANH BAO: khong khoi tao duoc loa I2S, chay tiep khong co am thanh\n");
  wifi_init();
}
