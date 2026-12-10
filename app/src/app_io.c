/* Product I/O (ESP-IDF v5.3): glue between the application and the components
 * audio_player, sd_audio, wifi_link and web_ui, plus the BOOT button.
 *  - Speaker: beeps and character clips are played by the audio_player task, never in the
 *    inference loop. Clips are /01/NNN_*.mp3 (Vietnamese) and /02/NNN_*.mp3 (English) on the card.
 *  - WiFi: the board runs its own access point APP_AP_SSID, the web page is at http://APP_AP_IP.
 *  - Web: the page shows the text being typed, refreshes every 300 ms through /state and sends
 *    its button commands through /cmd. The camera video is an MJPEG stream on port 81: the
 *    sensor JPEGs are sent as they are, so the board does no encoding.
 */
#include "app_io.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"
#include "driver/gpio.h"
#include "esp_check.h"
#include "esp_heap_caps.h"
#include "esp_log.h"

#include "app_camera_esp.h"
#include "app_selftest.h"
#include "image_provider.h"
#include "lcd_view.h"
#include "audio_player.h"
#include "audio_tracks.h"
#include "eval_log.h"
#include "sd_audio.h"
#include "web_ui.h"
#include "wifi_link.h"

static const char *TAG = "app_io";

/* ================= Sounds ================= */
#define T(f, ms) {(f), (ms)}
#define TAIL     T(0, 60)  // trailing silence so a tone does not ring into the next one

typedef struct { const audio_tone_t *seq; uint8_t n; } sound_t;
#define SOUND(...) {(const audio_tone_t[]){__VA_ARGS__}, sizeof((audio_tone_t[]){__VA_ARGS__}) / sizeof(audio_tone_t)}

static const sound_t SOUNDS[] = {
    [SND_BOOT]         = SOUND(T(1000, 120), TAIL),
    [SND_READY]        = SOUND(T(1200, 90), T(0, 40), T(1600, 90), T(0, 40), T(2000, 140), TAIL),
    [SND_KEY]          = SOUND(T(2000, 70), TAIL),
    [SND_SPACE]        = SOUND(T(1200, 70), TAIL),
    [SND_DELETE]       = SOUND(T(600, 150), TAIL),
    [SND_CONFIRM]      = SOUND(T(1500, 90), T(0, 40), T(2500, 120), TAIL),
    [SND_MODE]         = SOUND(T(1000, 90), T(0, 90)),  // repeated `arg` times
    [SND_CLIENT_JOIN]  = SOUND(T(2400, 50), T(0, 40), T(2400, 50), TAIL),
    [SND_CLIENT_LEAVE] = SOUND(T(900, 120), TAIL),
};

void app_io_sound(io_sound_t s, int arg) {
  if (!audio_player_ready() || (unsigned)s >= sizeof(SOUNDS) / sizeof(SOUNDS[0])) return;
  const sound_t *snd = &SOUNDS[s];
  if (s != SND_MODE) {
    (void)audio_player_tones(snd->seq, snd->n);
    return;
  }
  audio_tone_t seq[AUDIO_PLAYER_MAX_TONES];  // SND_MODE: `arg` beeps in one request
  size_t n = 0;
  for (int i = 0; i < arg && n + snd->n <= AUDIO_PLAYER_MAX_TONES; i++, n += snd->n)
    memcpy(&seq[n], snd->seq, snd->n * sizeof(audio_tone_t));
  if (n) (void)audio_player_tones(seq, n);
}

esp_err_t app_io_audio_init(void) {
  audio_player_config_t cfg = AUDIO_PLAYER_DEFAULT_CONFIG(APP_I2S_BCLK, APP_I2S_WS, APP_I2S_DOUT);
  cfg.volume_pct = APP_VOLUME_PCT;
  // Core 0 with WiFi; inference and the camera run on core 1 (main.cc, CONFIG_CAMERA_CORE1).
  // Priority above the application task (8), so decoding is never held up for long.
  cfg.task_core = 0;
  cfg.task_priority = 10;
  esp_err_t err = audio_player_init(&cfg);
  if (err == ESP_OK) {
    selftest_report("audio", ST_PASS, "I2S BCLK=%d LRC=%d DIN=%d, clock ok (listen for the boot beep)",
                    APP_I2S_BCLK, APP_I2S_WS, APP_I2S_DOUT);
  } else {
    selftest_report("audio", ST_FAIL, "%s: no sound at all", esp_err_to_name(err));
  }
  return err;
}

/* ================= Character clips (microSD) ================= */
#define NUM_FOLDERS 2  // index 0 = folder 01 (vi), 1 = folder 02 (en)

typedef char clip_path_t[AUDIO_PLAYER_MAX_PATH];
static clip_path_t (*s_clips)[AUDIO_TRACK_COUNT + 1] = NULL;  // [folder][track], "" = no file

static esp_err_t clips_init(void) {
  const sd_audio_config_t sd = {.clk_pin = APP_SD_CLK, .cmd_pin = APP_SD_CMD, .d0_pin = APP_SD_D0};
  esp_err_t err = sd_audio_mount(&sd);
  if (err != ESP_OK) {
    selftest_report("sd card", ST_WARN, "%s (%s): beeps instead of speech", esp_err_to_name(err),
                    err == ESP_FAIL ? "not FAT32" : "no card");
    return err;
  }

  s_clips = heap_caps_calloc_prefer(NUM_FOLDERS, sizeof(*s_clips), 2,
                                    MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT, MALLOC_CAP_8BIT);
  if (s_clips == NULL) {
    selftest_report("sd card", ST_WARN, "no memory for the clip table: beeps instead of speech");
    sd_audio_unmount();
    return ESP_ERR_NO_MEM;
  }

  // Look every track up once, so playback never scans the directory
  int found[NUM_FOLDERS] = {0};
  for (int f = 0; f < NUM_FOLDERS; f++) {
    for (int t = 1; t <= AUDIO_TRACK_COUNT; t++) {
      if (sd_audio_find(AUDIO_FOLDER_VI + f, t, s_clips[f][t], AUDIO_PLAYER_MAX_PATH) == ESP_OK) found[f]++;
      else s_clips[f][t][0] = 0;
    }
  }
  if (found[0] == AUDIO_TRACK_COUNT) {
    selftest_report("sd card", found[1] == AUDIO_TRACK_COUNT ? ST_PASS : ST_WARN,
                    "clips: 01 (vi) %d/%d, 02 (en) %d/%d%s", found[0], AUDIO_TRACK_COUNT, found[1],
                    AUDIO_TRACK_COUNT, found[1] == AUDIO_TRACK_COUNT ? "" : ", EN mode uses the vi clips");
  } else {
    selftest_report("sd card", ST_WARN, "clips: 01 (vi) %d/%d, 02 (en) %d/%d: missing ones are beeped",
                    found[0], AUDIO_TRACK_COUNT, found[1], AUDIO_TRACK_COUNT);
  }
  return ESP_OK;
}

bool app_io_say(uint16_t track, bool english) {
  if (!audio_player_ready() || s_clips == NULL || track == 0 || track > AUDIO_TRACK_COUNT) return false;
  int f = (english && s_clips[1][track][0]) ? 1 : 0;  // English falls back to the Vietnamese clip
  if (s_clips[f][track][0] == 0) return false;
  return audio_player_file(s_clips[f][track]) == ESP_OK;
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
  esp_err_t err = gpio_config(&cfg);
  if (err != ESP_OK) {
    selftest_report("button", ST_FAIL, "gpio_config GPIO%d: %s", APP_BUTTON_GPIO, esp_err_to_name(err));
    return err;
  }
  s_btn_prev = gpio_get_level(APP_BUTTON_GPIO);
  if (s_btn_prev == 0) {
    selftest_report("button", ST_WARN, "GPIO%d reads LOW at startup: held down or stuck", APP_BUTTON_GPIO);
  } else {
    selftest_report("button", ST_PASS, "GPIO%d released", APP_BUTTON_GPIO);
  }
  return ESP_OK;
}

bool app_io_button_pressed(void) {
  int now = gpio_get_level(APP_BUTTON_GPIO);
  bool pressed = (s_btn_prev == 1 && now == 0);  // the main loop runs every ~110 ms, so no extra debouncing is needed
  s_btn_prev = now;
  return pressed;
}

/* ================= WiFi access point ================= */
static void on_wifi_event(wifi_link_event_t ev, int clients, void *ctx) {
  (void)clients;
  (void)ctx;
  app_io_sound(ev == WIFI_LINK_EV_CLIENT_JOINED ? SND_CLIENT_JOIN : SND_CLIENT_LEAVE, 0);
}

void app_io_log_link_status(void) { wifi_link_log_status(); }

/* ================= Web ================= */
static QueueHandle_t s_cmd_q = NULL;

static const char PAGE[] =
"<!doctype html><html lang=\"vi\"><head><meta charset=\"utf-8\">"
"<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
"<title>Nhận diện ký hiệu tay</title><style>"
"body{font-family:Arial,sans-serif;background:#0f1412;color:#e8efe9;margin:0;padding:16px}"
"h3{margin:0 0 12px;color:#7fd1b0}"
"#txt{font-size:34px;line-height:1.35;min-height:96px;background:#1a2320;border-radius:10px;padding:14px;word-wrap:break-word}"
"#w{color:#ffd166;text-decoration:underline}"
".row{display:flex;flex-wrap:wrap;gap:8px;margin:12px 0;align-items:flex-end}"
".tag{background:#24312c;border-radius:8px;padding:8px 12px;font-size:16px}"
"#s.ok{color:#7fd1b0}#s.wait{color:#ffd166}#s.err{color:#ff7b72}"
"button{font-size:16px;background:#0b6e4f;color:#fff;border:0;border-radius:8px;padding:10px 14px}"
"button.alt{background:#5a3b2a}button.sm{font-size:14px;padding:6px 10px;background:#24312c}"
".seg button{background:#24312c;border-radius:0}.seg button:first-child{border-radius:8px 0 0 8px}"
".seg button:last-child{border-radius:0 8px 8px 0}.seg button.on{background:#0b6e4f;font-weight:bold}"
".cap b{color:#e8efe9}"
".cam{position:relative;display:inline-block;max-width:100%;line-height:0}"
"#cam{width:480px;max-width:100%;aspect-ratio:4/3;border-radius:8px;background:#000;display:block}"
"#box{position:absolute;border:2px solid #ffd166;box-sizing:border-box;pointer-events:none}"
"#inp{width:144px;height:144px;image-rendering:pixelated;border-radius:8px;background:#000;filter:grayscale(1)}"
".cap{font-size:13px;color:#9fb3a8;margin-top:4px}"
"select,#ew,#wssid,#wpass{font-size:15px;background:#1a2320;color:#e8efe9;border:1px solid #2f4039;border-radius:6px;padding:5px 8px}"
"#ew{width:8ch}#wssid,#wpass{width:16ch}"
"#edl{color:#e8efe9;background:#24312c;border-radius:8px;padding:6px 10px;font-size:14px}"
"details#wcfg{margin-top:12px;background:#161f1c;border-radius:10px;padding:8px 12px}"
"details#wcfg summary{cursor:pointer;font-size:14px;color:#9fb3a8;list-style:none}"
"details#wcfg summary b{color:#e8efe9}#wlink{color:#7fd1b0;margin-left:8px;font-weight:bold}"
"button:disabled{opacity:.5}#em,#wmsg{white-space:pre-line}"
"</style></head><body>"
"<h3>Nhận diện ngôn ngữ ký hiệu tay – ESP32-S3</h3>"
"<div class=\"row\"><span class=\"tag\">Trạng thái: <b id=\"s\">-</b></span></div>"
"<div class=\"row\"><span class=\"cap\">Chế độ:</span><span class=\"seg\">"
"<button id=\"mo0\" onclick=\"c('m_num')\">Số</button>"
"<button id=\"mo1\" onclick=\"c('m_telex')\">Tiếng Việt (Telex)</button>"
"<button id=\"mo2\" onclick=\"c('m_vi')\">Tiếng Việt</button>"
"<button id=\"mo3\" onclick=\"c('m_en')\">Tiếng Anh</button></span>"
"<span class=\"cap\">Giọng đọc: <b id=\"gv\">-</b></span>"
"<span class=\"seg\" id=\"lg\" style=\"display:none\"><button id=\"lv\" onclick=\"c('vi')\">VIE</button>"
"<button id=\"le\" onclick=\"c('en')\">ENG</button></span></div>"
"<div class=\"row\"><div><div class=\"cam\"><img id=\"cam\" alt=\"camera\"><div id=\"box\" style=\"left:12.5%;top:0;width:75%;height:100%\"></div></div>"
"<div class=\"cap\">Camera – đưa tay vào khung vàng</div></div>"
"<div><canvas id=\"inp\" width=\"96\" height=\"96\"></canvas>"
"<div class=\"cap\">Model thấy (96×96)</div></div></div>"
"<div class=\"row\"><button class=\"sm\" id=\"cb\" onclick=\"cam()\">Tắt camera</button>"
"<button class=\"sm\" id=\"vb\" onclick=\"vf()\">Lật dọc: -</button>"
"<button class=\"sm\" id=\"hb\" onclick=\"hm()\">Lật ngang: -</button>"
"<a href=\"/snap_model\" target=\"_blank\" style=\"color:#e8efe9;text-decoration:none;background:#24312c;border-radius:8px;padding:6px 10px;font-size:14px\">Model input</a>"
"<span class=\"cap\">Camera: <b id=\"f\">-</b> khung/giây</span></div>"
"<div class=\"cap\" id=\"vw\" style=\"display:none;color:#ffd166\">⚠ Thử nghiệm: hướng ảnh khác mặc định "
"(giống lúc chụp dataset), model có thể nhận sai. Khởi động lại board sẽ về mặc định.</div>"
"<div id=\"txt\"><span id=\"t\"></span><span id=\"w\"></span></div>"
"<div class=\"row\"><span class=\"tag\">Chế độ: <b id=\"m\">-</b></span>"
"<span class=\"tag\">Đang thấy: <b id=\"l\">-</b> <span id=\"p\"></span></span>"
"<span class=\"tag\">Đã nhận: <b id=\"n\">0</b> ký hiệu</span></div>"
"<div class=\"row\"><button onclick=\"c('space')\">Cách</button>"
"<button onclick=\"c('del')\">Xoá 1 ký tự</button>"
"<button onclick=\"c('ok')\">Chốt từ</button>"
"<button class=\"alt\" onclick=\"c('clear')\">Xoá hết</button></div>"
/* Rating of the recognition, handled by app/web/eval.js */
"<div class=\"row\"><span class=\"tag\">Đang thử: <select id=\"ex\"><option value=\"\">-</option></select></span>"
"<button class=\"sm\" id=\"en\" title=\"Ký hiệu chưa thử tiếp theo (phím N)\">Tiếp (N)</button>"
"<button id=\"ed\" disabled title=\"Phím D\">Đúng</button><button id=\"es\" class=\"alt\" disabled title=\"Phím S\">Sai</button>"
"<span class=\"tag\">Đúng <b id=\"nd\">0</b> · Sai <b id=\"ns\">0</b> · <b id=\"ep\">0/0</b></span>"
"<button class=\"sm\" id=\"eu\" disabled title=\"Phím Z\">Bỏ lần cuối</button>"
"<input id=\"ew\" value=\"nguyen\" maxlength=\"48\" aria-label=\"Tên người thử\">"
"<button class=\"sm\" id=\"ez\" disabled>Xuất ZIP</button><a id=\"edl\" hidden>Tải ZIP</a></div>"
"<div class=\"cap\" id=\"em\">Chọn ký hiệu đang làm rồi bấm Đúng (D), Sai (S) hoặc Tiếp (N).</div>"
"<details id=\"wcfg\"><summary>Wi-Fi ngoài (giữ Internet): <b id=\"wst\">chưa cài</b>"
"<a id=\"wlink\" hidden target=\"_blank\"></a></summary>"
"<div class=\"row\" style=\"margin:8px 0 4px\">"
"<input id=\"wssid\" maxlength=\"32\" placeholder=\"Tên Wi-Fi 2.4GHz\" autocomplete=\"off\">"
"<input id=\"wpass\" type=\"password\" maxlength=\"63\" placeholder=\"Mật khẩu (8-63 ký tự)\" autocomplete=\"off\">"
"<button class=\"sm\" onclick=\"wsave()\">Lưu &amp; nối</button>"
"<button class=\"sm alt\" onclick=\"wclr()\">Quên Wi-Fi</button></div>"
"<div class=\"cap\" id=\"wmsg\">Nhập Wi-Fi 2.4 GHz (nhà/hotspot). ESP tự nhớ vào NVS; mất mạng vẫn dự phòng tại 192.168.4.1.</div>"
"</details>"
"<script>"
"const $=i=>document.getElementById(i);"
"const ST={ready:['Sẵn sàng','ok'],boot:['Đang khởi động...','wait'],camera:['Đang chờ camera...','wait'],fault:['Lỗi: model không chạy','err']};"
"function c(x){fetch('/cmd?c='+x,{method:'POST'})}"
"let VF=null,HM=null;function vf(){if(VF!==null)c(VF?'vflip_off':'vflip_on')}"
"function hm(){if(HM!==null)c(HM?'hmirror_off':'hmirror_on')}"
"let S=null,evalState=()=>{};async function u(){try{const r=await fetch('/state');const s=await r.json();"
"const st=ST[s.st]||[s.st||'-',''];$('s').textContent=st[0];$('s').className=st[1];"
"$('f').textContent=s.fps;"
"VF=!!s.vf;$('vb').textContent='Lật dọc: '+(VF?'BẬT':'TẮT')+(s.vf==s.vf0?' (mặc định)':'');"
"$('vb').style.background=s.vf==s.vf0?'':'#8a5a00';"
"HM=!!s.hm;$('hb').textContent='Lật ngang: '+(HM?'BẬT':'TẮT')+(s.hm==s.hm0?' (mặc định)':'');"
"$('hb').style.background=s.hm==s.hm0?'':'#8a5a00';"
"$('vw').style.display=(s.vf==s.vf0&&s.hm==s.hm0)?'none':'';"
"for(let i=0;i<4;i++)$('mo'+i).className=s.mi==i?'on':'';"
"$('gv').textContent=s.lang=='en'?'English':'Tiếng Việt';$('lg').style.display=s.mi==0?'':'none';"
"$('lv').className=s.lang=='vi'?'on':'';$('le').className=s.lang=='en'?'on':'';"
"$('t').textContent=s.text;$('w').textContent=s.word;$('m').textContent=s.mode;"
"$('l').textContent=s.last||'-';$('p').textContent=s.last?s.pct+'%':'';$('n').textContent=s.n;"
"const wl=$('wlink'),ws=$('wst');"
"if(s.wi==='ok'&&s.wip){ws.textContent='đã nối '+s.ws;wl.textContent='http://'+s.wip;wl.href='http://'+s.wip;wl.hidden=false;}"
"else if(s.wi==='conn'){ws.textContent='đang nối '+s.ws+'...';wl.hidden=true;}"
"else if(s.wi==='fail'){ws.textContent='không nối được '+s.ws;wl.hidden=true;}"
"else{ws.textContent='chưa cài';wl.hidden=true;}"
"S=s;}"
"catch(e){S=null;$('s').textContent='Mất kết nối';$('s').className='err';}evalState();"
"setTimeout(u,300)}u();"
"async function wpost(body,okMsg){const m=$('wmsg');m.textContent='Đang gửi...';try{"
"const r=await fetch('/wifi',{method:'POST',headers:{'Content-Type':'application/x-www-form-urlencoded'},body});"
"const j=await r.json();m.textContent=j.ok?okMsg:('Lỗi: '+(j.err||'không hợp lệ'));"
"}catch(e){m.textContent='Không gửi được tới board.';}}"
"function wsave(){const s=$('wssid').value.trim(),p=$('wpass').value;"
"if(!s){$('wmsg').textContent='Hãy nhập tên Wi-Fi.';return;}"
"if(p.length>0&&p.length<8){$('wmsg').textContent='Mật khẩu WPA2 cần 8-63 ký tự (hoặc để trống nếu mở).';return;}"
"$('wpass').value='';wpost('s='+encodeURIComponent(s)+'&p='+encodeURIComponent(p),'Đã lưu '+s+'. Đang kết nối...');}"
"function wclr(){$('wpass').value='';wpost('clear=1','Đã xóa Wi-Fi ngoài.');}"
/* Camera: MJPEG stream from port 81 (reconnects after an error). The yellow box is the square the
 * model sees; the canvas copies that square at the model resolution, in gray, every 150 ms. */
"let on=true;const im=$('cam'),cx=$('inp').getContext('2d');"
"const SRC=location.protocol+'//'+location.hostname+':81/stream';"
"function go(){im.src=SRC+'?t='+Date.now()}"
"im.onerror=()=>{if(on)setTimeout(go,1000)};"
"function cam(){on=!on;$('cb').textContent=on?'Tắt camera':'Bật camera';if(on)go();else im.src='data:,'}"
"setInterval(()=>{const w=im.naturalWidth,h=im.naturalHeight;if(!on||!w)return;"
"const q=Math.min(w,h),b=$('box').style;"
"b.left=(w-q)/2/w*100+'%';b.width=q/w*100+'%';b.top=(h-q)/2/h*100+'%';b.height=q/h*100+'%';"
"try{cx.drawImage(im,(w-q)/2,(h-q)/2,q,q,0,0,96,96)}catch(e){}},150);"
"go();"
"</script><script src=\"/eval.js\"></script></body></html>";

static esp_err_t snap_model_handler(httpd_req_t *req) {
  enum { W = 96, H = 96, HDR = 14 + 40 + 256 * 4, IMG = W * H, TOTAL = HDR + IMG };
  uint8_t *bmp = heap_caps_malloc(TOTAL, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  if (bmp == NULL) {
    httpd_resp_send_500(req);
    return ESP_OK;
  }
  if (!image_provider_copy_last_gray(bmp + HDR, IMG, NULL)) {
    heap_caps_free(bmp);
    httpd_resp_set_status(req, "503 Service Unavailable");
    httpd_resp_set_type(req, "text/plain");
    return httpd_resp_sendstr(req, "no model frame yet");
  }
  // Flip 96x96 rows in-place to BMP bottom-up order (row width 96 is already 4-byte aligned)
  uint8_t row_tmp[W];
  uint8_t *px = bmp + HDR;
  for (int y = 0; y < H / 2; y++) {
    uint8_t *top = px + (size_t)y * W;
    uint8_t *bot = px + (size_t)(H - 1 - y) * W;
    memcpy(row_tmp, top, W);
    memcpy(top, bot, W);
    memcpy(bot, row_tmp, W);
  }
  memset(bmp, 0, HDR);
  // BITMAPFILEHEADER (14 bytes)
  bmp[0] = 'B'; bmp[1] = 'M';
  bmp[2] = (uint8_t)(TOTAL & 0xFF); bmp[3] = (uint8_t)((TOTAL >> 8) & 0xFF);
  bmp[4] = (uint8_t)((TOTAL >> 16) & 0xFF); bmp[5] = (uint8_t)((TOTAL >> 24) & 0xFF);
  bmp[10] = (uint8_t)(HDR & 0xFF); bmp[11] = (uint8_t)((HDR >> 8) & 0xFF);
  // BITMAPINFOHEADER (40 bytes)
  bmp[14] = 40;
  bmp[18] = W;
  bmp[22] = H;
  bmp[26] = 1;   // planes
  bmp[28] = 8;   // 8 bpp grayscale
  bmp[34] = (uint8_t)(IMG & 0xFF); bmp[35] = (uint8_t)((IMG >> 8) & 0xFF);
  bmp[46] = 0; bmp[47] = 1;  // biClrUsed = 256
  bmp[50] = 0; bmp[51] = 1;  // biClrImportant = 256
  // 256-entry grayscale BGRA palette (1024 bytes)
  for (int i = 0; i < 256; i++) {
    uint8_t *e = bmp + 54 + i * 4;
    e[0] = (uint8_t)i; e[1] = (uint8_t)i; e[2] = (uint8_t)i; e[3] = 0;
  }
  esp_err_t err = httpd_resp_set_type(req, "image/bmp");
  if (err == ESP_OK) err = httpd_resp_set_hdr(req, "Cache-Control", "no-store");
  if (err == ESP_OK) err = httpd_resp_send(req, (const char *)bmp, TOTAL);
  heap_caps_free(bmp);
  return err;
}

static bool on_web_cmd(const char *cmd, void *ctx) {
  (void)ctx;
  static const struct { const char *name; io_cmd_t cmd; } MAP[] = {
      {"space", IO_CMD_SPACE}, {"del", IO_CMD_DELETE}, {"ok", IO_CMD_CONFIRM},
      {"clear", IO_CMD_CLEAR}, {"vi", IO_CMD_LANG_VI},  {"en", IO_CMD_LANG_EN},
      {"m_num", IO_CMD_MODE_NUM}, {"m_telex", IO_CMD_MODE_VI_TELEX}, {"m_vi", IO_CMD_MODE_VI},
      {"m_en", IO_CMD_MODE_EN}, {"vflip_on", IO_CMD_VFLIP_ON}, {"vflip_off", IO_CMD_VFLIP_OFF},
      {"hmirror_on", IO_CMD_HMIRROR_ON}, {"hmirror_off", IO_CMD_HMIRROR_OFF},
  };
  for (size_t i = 0; i < sizeof(MAP) / sizeof(MAP[0]); i++) {
    if (strcmp(cmd, MAP[i].name) == 0) {
      uint8_t c = (uint8_t)MAP[i].cmd;
      if (xQueueSend(s_cmd_q, &c, 0) == pdTRUE) return true;
      ESP_LOGW(TAG, "command queue full, dropping '%s'", cmd);
      return false;
    }
  }
  return false;
}

io_cmd_t app_io_get_cmd(void) {
  uint8_t c;
  if (s_cmd_q && xQueueReceive(s_cmd_q, &c, 0) == pdTRUE) return (io_cmd_t)c;
  return IO_CMD_NONE;
}

static int hex_val(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

static bool form_decode_field(const char *src, size_t len, char *dst, size_t cap) {
  if (!dst || cap == 0) return false;
  size_t out = 0;
  for (size_t i = 0; i < len; i++) {
    char ch = src[i];
    if (ch == '+') {
      ch = ' ';
    } else if (ch == '%') {
      if (i + 2 >= len) return false;
      int hi = hex_val(src[i + 1]), lo = hex_val(src[i + 2]);
      if (hi < 0 || lo < 0) return false;
      int v = (hi << 4) | lo;
      if (v == 0) return false;  // reject embedded NUL
      ch = (char)v;
      i += 2;
    }
    if (out + 1 >= cap) return false;
    dst[out++] = ch;
  }
  dst[out] = '\0';
  return true;
}

static esp_err_t wifi_json_resp(httpd_req_t *req, const char *status, const char *body) {
  httpd_resp_set_status(req, status);
  httpd_resp_set_type(req, "application/json; charset=utf-8");
  httpd_resp_set_hdr(req, "Cache-Control", "no-store");
  return httpd_resp_send(req, body, HTTPD_RESP_USE_STRLEN);
}

static esp_err_t wifi_handler(httpd_req_t *req) {
  if (!web_ui_check_same_origin(req)) return ESP_OK;
  if (req->content_len == 0 || req->content_len > 320) {
    (void)wifi_json_resp(req, "400 Bad Request", "{\"ok\":false,\"err\":\"body size\"}");
    return ESP_FAIL;  // close socket so unread body cannot desync keep-alive
  }
  char body[321];
  size_t got = 0;
  int timeouts = 0;
  while (got < req->content_len) {
    int r = httpd_req_recv(req, body + got, req->content_len - got);
    if (r == HTTPD_SOCK_ERR_TIMEOUT && ++timeouts <= 3) continue;
    if (r <= 0) {
      memset(body, 0, sizeof body);
      return ESP_FAIL;
    }
    got += (size_t)r;
  }
  body[got] = '\0';

  bool do_clear = false;
  bool has_s = false;
  char ssid[33] = "";
  char pass[64] = "";
  bool parse_ok = true;

  const char *p = body;
  while (*p && parse_ok) {
    const char *amp = strchr(p, '&');
    size_t seg = amp ? (size_t)(amp - p) : strlen(p);
    const char *eq = memchr(p, '=', seg);
    if (eq) {
      size_t klen = (size_t)(eq - p);
      const char *val = eq + 1;
      size_t vlen = seg - klen - 1;
      if (klen == 5 && memcmp(p, "clear", 5) == 0 && vlen == 1 && val[0] == '1') {
        do_clear = true;
      } else if (klen == 1 && p[0] == 's') {
        has_s = true;
        parse_ok = form_decode_field(val, vlen, ssid, sizeof ssid);
      } else if (klen == 1 && p[0] == 'p') {
        parse_ok = form_decode_field(val, vlen, pass, sizeof pass);
      }
    }
    p = amp ? amp + 1 : p + seg;
  }
  memset(body, 0, sizeof body);

  esp_err_t ret = ESP_OK;
  if (!parse_ok) {
    ret = wifi_json_resp(req, "400 Bad Request", "{\"ok\":false,\"err\":\"invalid encoding or length\"}");
  } else if (do_clear) {
    esp_err_t err = wifi_link_clear_sta();
    ret = (err == ESP_OK)
        ? wifi_json_resp(req, "200 OK", "{\"ok\":true}")
        : wifi_json_resp(req, "500 Internal Server Error", "{\"ok\":false,\"err\":\"clear failed\"}");
  } else if (!has_s || ssid[0] == '\0') {
    ret = wifi_json_resp(req, "400 Bad Request", "{\"ok\":false,\"err\":\"missing ssid\"}");
  } else {
    esp_err_t err = wifi_link_set_sta(ssid, pass);
    ret = (err == ESP_OK)
        ? wifi_json_resp(req, "200 OK", "{\"ok\":true}")
        : wifi_json_resp(req, "400 Bad Request", "{\"ok\":false,\"err\":\"invalid ssid or password\"}");
  }
  memset(pass, 0, sizeof pass);
  return ret;
}

void app_io_publish(const io_view_t *v) {
  static char t[820], w[210], buf[1400];  // only the application task publishes
  char m[40], l[32], s[24], g[8], ws[72], wip[24];
  if (!web_ui_running()) return;
  wifi_link_sta_info_t sta;
  wifi_link_get_sta(&sta);
  web_ui_json_str(s, sizeof(s), v->status);
  web_ui_json_str(t, sizeof(t), v->text);
  web_ui_json_str(w, sizeof(w), v->word);
  web_ui_json_str(m, sizeof(m), v->mode);
  web_ui_json_str(g, sizeof(g), v->lang);
  web_ui_json_str(l, sizeof(l), v->last);
  web_ui_json_str(ws, sizeof(ws), sta.ssid);
  web_ui_json_str(wip, sizeof(wip), sta.ip);
  int len = snprintf(buf, sizeof(buf),
                     "{\"st\":%s,\"text\":%s,\"word\":%s,\"mode\":%s,\"mi\":%d,\"lang\":%s,\"last\":%s,\"pct\":%d,"
                     "\"n\":%u,\"fps\":%.1f,\"vf\":%d,\"vf0\":%d,\"hm\":%d,\"hm0\":%d,\"sq\":%" PRIu64 ",\"gen\":%" PRIu64
                     ",\"boot\":\"%08x\",\"wi\":\"%s\",\"ws\":%s,\"wip\":%s}",
                     s, t, w, m, v->mode_id, g, l, v->last_pct, v->accepted, (double)v->cam_fps,
                     (int)app_camera_get_vflip(), APP_CAMERA_VFLIP, (int)app_camera_get_hmirror(), APP_CAMERA_HMIRROR,
                     v->seq, v->gen, (unsigned)eval_log_boot_id(),
                     wifi_link_sta_state_str(sta.state), ws, wip);
  if (len < 0 || (size_t)len >= sizeof(buf)) {
    ESP_LOGW(TAG, "web state truncated (len=%d)", len);
    return;
  }
  esp_err_t err = web_ui_set_state(buf);
  // A busy /state read may skip a normal frame. Retry invalidation so the old sequence cannot persist.
  while (v->seq == 0 && err == ESP_ERR_TIMEOUT) {
    vTaskDelay(1);
    err = web_ui_set_state(buf);
  }
}

/* ================= Display ================= */
// The TFT shows the same camera frames as the web stream. It is optional: a failure is a warning.
static void lcd_init(void) {
#if APP_LCD_ENABLE
  lcd_view_config_t lc = LCD_VIEW_DEFAULT_CONFIG(image_provider_get_jpeg);
  lc.panel.pin_sck = APP_LCD_SCK;
  lc.panel.pin_mosi = APP_LCD_SDA;
  lc.panel.pin_cs = APP_LCD_CS;
  lc.panel.pin_dc = APP_LCD_A0;
  lc.panel.pin_rst = APP_LCD_RST;
  lc.panel.pin_bl = APP_LCD_LED;
  lc.panel.pclk_hz = APP_LCD_PCLK_HZ;
  lc.panel.rotation = APP_LCD_ROTATION;
  lc.show_fps = APP_LCD_SHOW_FPS;
  lc.show_roi = APP_LCD_SHOW_ROI;
  lc.max_fps = APP_LCD_MAX_FPS;
  esp_err_t err = lcd_view_start(&lc);
  if (err == ESP_OK) {
    selftest_report("display", ST_PASS, "ST7735 on SPI (SCK=%d SDA=%d CS=%d A0=%d)%s%s", APP_LCD_SCK,
                    APP_LCD_SDA, APP_LCD_CS, APP_LCD_A0, APP_LCD_SHOW_FPS ? ", fps shown" : "",
                    APP_LCD_SHOW_ROI ? ", model box" : "");
  } else {
    selftest_report("display", ST_WARN, "%s: no camera view on the display", esp_err_to_name(err));
  }
#endif
}

/* ================= Init ================= */
esp_err_t app_io_init(void) {
  esp_err_t first_err = ESP_OK;
  esp_err_t err;
#define KEEP_FIRST(e) do { if ((e) != ESP_OK && first_err == ESP_OK) first_err = (e); } while (0)

  s_cmd_q = xQueueCreate(8, sizeof(uint8_t));
  if (s_cmd_q == NULL) return ESP_ERR_NO_MEM;

  KEEP_FIRST(button_init());
  lcd_init();  // shows "no cam" until the camera starts

  if (audio_player_ready()) {
    (void)clips_init();  // not an error: without clips the firmware beeps
  } else {
    selftest_report("sd card", ST_WARN, "skipped: no speaker");
  }

  wifi_link_config_t wc = WIFI_LINK_DEFAULT_CONFIG(APP_AP_SSID, APP_AP_PASS);
  wc.ip = APP_AP_IP;
  wc.channel = APP_AP_CHANNEL;
  wc.max_clients = APP_AP_MAX_CLIENTS;
  wc.tx_power = APP_WIFI_TXPWR;
  wc.on_event = on_wifi_event;
  err = wifi_link_start(&wc);
  if (err == ESP_OK) {
    selftest_report("wifi", ST_PASS, "access point '%s', channel %d", APP_AP_SSID, APP_AP_CHANNEL);
  } else {
    selftest_report("wifi", ST_FAIL, "%s: no web page", esp_err_to_name(err));
    KEEP_FIRST(err);
  }

  if (err == ESP_OK) {
    web_ui_config_t uc = WEB_UI_DEFAULT_CONFIG(PAGE);
    uc.state_max = 1400;
    uc.on_cmd = on_web_cmd;
    err = web_ui_start(&uc);
    if (err == ESP_OK) {
      const httpd_uri_t snap_uri = {.uri = "/snap_model", .method = HTTP_GET, .handler = snap_model_handler};
      esp_err_t snap_err = web_ui_add_handler(&snap_uri);
      if (snap_err != ESP_OK) {
        ESP_LOGW(TAG, "failed to register /snap_model (%s): continuing without model snapshot",
                 esp_err_to_name(snap_err));
      }
      const httpd_uri_t wifi_uri = {.uri = "/wifi", .method = HTTP_POST, .handler = wifi_handler};
      esp_err_t wifi_err = web_ui_add_handler(&wifi_uri);
      if (wifi_err != ESP_OK) {
        ESP_LOGW(TAG, "failed to register /wifi (%s): STA web setup unavailable", esp_err_to_name(wifi_err));
      }
      const esp_err_t eval_err = eval_log_register_web();
      if (eval_err != ESP_OK) ESP_LOGW(TAG, "rating endpoints: %s", esp_err_to_name(eval_err));
      // Video viewers run on core 0 below the audio task, so speech is never starved
      web_ui_stream_config_t sc = WEB_UI_STREAM_DEFAULT_CONFIG(image_provider_get_jpeg);
      sc.port = APP_VIDEO_PORT;
      err = web_ui_stream_start(&sc);
    }
    if (err == ESP_OK) selftest_report("web", ST_PASS, "http://%s, video on port %d", APP_AP_IP, APP_VIDEO_PORT);
    else selftest_report("web", ST_FAIL, "%s", esp_err_to_name(err));
    KEEP_FIRST(err);
  } else {
    selftest_report("web", ST_FAIL, "skipped: no WiFi");
  }
#undef KEEP_FIRST
  return first_err;
}
