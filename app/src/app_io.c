/* Product I/O (ESP-IDF v5.3): glue between the application and the components
 * audio_player, sd_audio, wifi_link and web_ui, plus the BOOT button.
 *  - Speaker: beeps and character clips are played by the audio_player task, never in the
 *    inference loop. Clips are /01/NNN_*.mp3 (Vietnamese) and /02/NNN_*.mp3 (English) on the card.
 *  - WiFi: AP+STA (SoftAP fallback at http://APP_AP_IP + optional NVS-persisted upstream STA).
 *  - Web: redesigned light/dark VI/EN UI, refreshes every 300 ms through /state, sends commands
 *    through POST /cmd and upstream Wi-Fi config through POST /wifi. Camera video is an MJPEG
 *    stream on port 81: sensor JPEGs are sent as they are, so the board does no encoding.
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
// "Camera off" on the page only stops the video in the browsers; the board keeps capturing and
// recognising. The flag is shared here so every open page shows the same state.
static volatile int s_web_cam = 1;

static const char PAGE[] =
"<!doctype html><html lang=\"vi\"><head><meta charset=\"utf-8\">\n"
"<meta name=\"viewport\" content=\"width=device-width,initial-scale=1,viewport-fit=cover\">\n"
"<meta name=\"color-scheme\" content=\"light dark\">\n"
"<title>Nhận diện ký hiệu tay</title>\n"
"<script>/* Light or dark: the saved choice, else the system setting */\n"
"(function(){var t;try{t=localStorage.getItem('hsr-theme')}catch(e){}\n"
"if(t!='light'&&t!='dark')t=matchMedia('(prefers-color-scheme: dark)').matches?'dark':'light';\n"
"document.documentElement.dataset.theme=t})()</script><style>\n"
"/* One rule for colour: amber (the colour of the model box) marks what the model is reading now:\n"
" * the box, the word being spelled, the confidence. Committed text and buttons stay neutral. */\n"
":root{--bg:#f4f3ef;--panel:#fcfbf8;--sunk:#e9e7e0;--raise:#fff;--ink:#1b1b19;--mute:#6b695f;--line:#dedbd2;\n"
" --amb:#f2b632;--amb-bg:rgba(242,182,50,.3);--ok:#2f7d4f;--wait:#a86a12;--err:#b8322a;--r:10px;\n"
" --mono:ui-monospace,\"SF Mono\",Menlo,Consolas,\"Liberation Mono\",monospace}\n"
"[data-theme=dark]{color-scheme:dark;--bg:#121211;--panel:#1a1a18;--sunk:#252522;--raise:#363531;--ink:#ecebe5;--mute:#8f8d84;--line:#2d2c28;\n"
" --amb-bg:rgba(242,182,50,.17);--ok:#5fb684;--wait:#d9a148;--err:#ef7a70}\n"
"[data-theme=light]{color-scheme:light}\n"
"*{box-sizing:border-box}\n"
"[hidden]{display:none!important}\n"
"body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.45 system-ui,-apple-system,\"Segoe UI\",Roboto,\"Helvetica Neue\",Arial,sans-serif;-webkit-text-size-adjust:100%}\n"
"button{font:inherit;color:inherit;background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:8px 12px;min-height:38px;cursor:pointer;display:inline-flex;align-items:center;justify-content:center;gap:6px;-webkit-tap-highlight-color:transparent}\n"
"button:hover{border-color:var(--mute)}\n"
"button:active,button.hit{transform:translateY(1px)}\n"
"button:focus-visible{outline:2px solid var(--amb);outline-offset:2px}\n"
"button:disabled{opacity:.45;cursor:default}\n"
".label{font-size:12px;color:var(--mute)}\n"
".num{font-family:var(--mono);font-variant-numeric:tabular-nums}\n"
"\n"
"/* Header */\n"
".top{display:flex;flex-wrap:wrap;align-items:center;gap:8px 16px;padding:12px 24px;background:var(--bg);border-bottom:1px solid var(--line);position:sticky;top:0;z-index:3}\n"
"h1{margin:0;font-size:16px;font-weight:600;display:flex;align-items:center;gap:10px}\n"
".mark{width:18px;height:18px;flex:none;color:var(--amb)}\n"
"h1 small{font:500 11px var(--mono);color:var(--mute);border:1px solid var(--line);border-radius:4px;padding:1px 6px}\n"
".hd-r{display:flex;align-items:center;gap:12px;margin-left:auto}\n"
".status{display:flex;align-items:center;gap:7px;font-size:13px;white-space:nowrap;padding:4px 10px;border:1px solid var(--line);border-radius:999px}\n"
".dot{width:7px;height:7px;border-radius:50%;background:var(--mute)}\n"
".status.ok .dot{background:var(--ok)}.status.wait .dot{background:var(--wait)}.status.err .dot{background:var(--err)}\n"
".status.err{color:var(--err);border-color:currentColor}\n"
"\n"
"/* Layout: camera left, typing right (laptop); text first, camera below (phone) */\n"
"main{display:grid;gap:0 28px;max-width:1240px;margin:0 auto;padding:24px 24px 14px;align-items:start;\n"
" grid-template-columns:minmax(0,1.25fr) minmax(320px,1fr);\n"
" grid-template-rows:auto auto auto 1fr;\n"
" grid-template-areas:\"left modes\" \"left out\" \"left seen\" \"left act\"}\n"
"/* Camera and model input stack in their own column, so a long text on the right does not move them */\n"
".left{grid-area:left;display:flex;flex-direction:column;gap:14px;min-width:0}\n"
".viewer{grid-area:cam}.camtools{grid-area:tools}.modes{grid-area:modes}.output{grid-area:out}.seen{grid-area:seen}.actions{grid-area:act}\n"
"\n"
"/* Camera: the model square is drawn as corner marks over a faint outline */\n"
".viewer{position:relative;background:#000;border-radius:var(--r);overflow:hidden;line-height:0}\n"
"#cam{display:block;width:100%;aspect-ratio:4/3;object-fit:fill;background:#000}\n"
"#box{position:absolute;pointer-events:none;outline:1px solid rgba(242,182,50,.35);outline-offset:-1px;\n"
" --g:linear-gradient(var(--amb),var(--amb));\n"
" background:var(--g) 0 0/24px 3px,var(--g) 0 0/3px 24px,var(--g) 100% 0/24px 3px,var(--g) 100% 0/3px 24px,\n"
"  var(--g) 0 100%/24px 3px,var(--g) 0 100%/3px 24px,var(--g) 100% 100%/24px 3px,var(--g) 100% 100%/3px 24px;background-repeat:no-repeat}\n"
"#off{position:absolute;inset:0;display:grid;place-items:center;color:#a5a39b;font-size:14px;line-height:1.4;background:#0c0c0b}\n"
".hud{position:absolute;left:10px;top:10px;z-index:1;display:flex;align-items:center;gap:7px;padding:5px 9px;border-radius:6px;background:rgba(0,0,0,.55);color:#eee;font:11px/1 var(--mono);letter-spacing:.04em}\n"
".rec{width:6px;height:6px;border-radius:50%;background:#e5484d}\n"
"\n"
"/* Model input strip under the camera */\n"
".strip{display:flex;align-items:center;gap:14px;flex-wrap:wrap;padding:10px;background:var(--panel);border:1px solid var(--line);border-radius:var(--r)}\n"
".inpw{position:relative;flex:none;line-height:0}\n"
"#inp{width:144px;height:144px;image-rendering:pixelated;border-radius:6px;background:#000;filter:grayscale(1)}\n"
".zoom{position:absolute;top:5px;right:5px;min-height:0;width:26px;height:26px;padding:0;border:0;border-radius:6px;background:rgba(0,0,0,.55);color:#fff}\n"
".zoom:hover{background:rgba(0,0,0,.85)}\n"
".zoom svg{width:14px;height:14px}\n"
".meta{display:flex;flex-direction:column;gap:2px;font-size:13px;line-height:1.35}\n"
".meta b{font-size:14px;font-weight:600}\n"
".meta span{color:var(--mute)}\n"
".tools{display:flex;flex-wrap:wrap;gap:6px;margin-left:auto;align-self:flex-end}\n"
".tools button{min-height:32px;padding:5px 10px;font-size:13px;background:transparent}\n"
".tools button.changed{border-color:var(--wait);color:var(--wait)}\n"
".notice{margin:10px 0 0;padding:8px 12px;font-size:13px;border:1px solid rgba(217,161,72,.45);border-radius:8px;background:rgba(217,161,72,.1)}\n"
"\n"
"/* Right column: modes, text and recognition read as one panel; the keys sit below it */\n"
".modes,.output,.seen{background:var(--panel);border:1px solid var(--line);border-top:0;padding:16px 18px}\n"
".modes{border-top:1px solid var(--line);border-radius:var(--r) var(--r) 0 0}\n"
".seen{border-radius:0 0 var(--r) var(--r)}\n"
".row{display:flex;justify-content:space-between;align-items:baseline;gap:8px;flex-wrap:wrap}\n"
"\n"
"/* Segmented controls */\n"
".seg{display:grid;grid-template-columns:repeat(4,1fr);gap:3px;margin-top:10px;padding:3px;background:var(--sunk);border-radius:9px}\n"
".seg button{border:0;border-radius:7px;background:transparent;color:var(--mute);padding:6px;min-height:36px}\n"
".seg button:hover{color:var(--ink)}\n"
".seg button.on{background:var(--raise);color:var(--ink);font-weight:600;box-shadow:0 1px 2px rgba(0,0,0,.12)}\n"
".seg2{grid-template-columns:repeat(2,1fr);max-width:260px}\n"
".theme{min-height:0;width:32px;height:32px;padding:0;border-radius:8px;background:transparent;color:var(--mute)}\n"
".theme:hover{color:var(--ink)}\n"
".theme svg{width:16px;height:16px}\n"
"[data-theme=dark] .sun,[data-theme=light] .moon{display:none}\n"
".seg.ui{display:inline-grid;grid-template-columns:1fr 1fr;margin:0;padding:2px;border-radius:7px}\n"
".seg.ui button{min-height:26px;padding:2px 9px;font:600 11px var(--mono);letter-spacing:.04em;border-radius:5px}\n"
"#lg{margin-top:12px}\n"
"\n"
"/* Typed text: the word being spelled is highlighted in amber until it is confirmed */\n"
".txt{margin:8px 0 0;max-height:calc(1.35em * 5);overflow-y:auto;font-size:clamp(26px,3vw,38px);line-height:1.35;white-space:pre-wrap;overflow-wrap:anywhere;scrollbar-width:none;\n"
" display:flex;flex-direction:column-reverse}  /* reversed: the scroll stays on the newest line */\n"
".txt .in{flex:none;min-height:2.7em}\n"
".txt::-webkit-scrollbar{display:none}\n"
"#w{background:var(--amb-bg);box-shadow:inset 0 -2px 0 var(--amb);border-radius:3px 3px 0 0;padding:0 2px}\n"
"#w:empty{padding:0;box-shadow:none}\n"
".caret{display:inline-block;width:2px;height:1em;margin-left:2px;vertical-align:-.12em;background:var(--amb);animation:blink 1s steps(1) infinite}\n"
"@keyframes blink{50%{opacity:0}}\n"
"#ph{display:inline-block;vertical-align:middle;margin-left:8px;font-size:15px;line-height:1.4;color:var(--mute);white-space:normal}\n"
"\n"
"/* What the model sees now */\n"
".seen{display:flex;align-items:center;gap:16px}\n"
"#l{flex:none;display:grid;place-items:center;width:60px;height:60px;overflow:hidden;border-radius:10px;background:var(--sunk);font-size:32px;line-height:1;font-weight:700;text-align:center}\n"
"#l.cmd{font-weight:400;box-shadow:inset 0 0 0 2px var(--amb)}\n"
"#l.long{font-size:12px;line-height:1.15;overflow-wrap:anywhere;padding:4px}\n"
"#lk{color:var(--ink);font-weight:600}\n"
".conf{flex:1;min-width:0}\n"
"#p{font-size:13px;color:var(--ink)}\n"
".bar{height:6px;margin-top:8px;border-radius:3px;background:var(--sunk);overflow:hidden}\n"
".bar i{display:block;height:100%;width:0;background:var(--amb);border-radius:3px;transition:width .2s}\n"
".cnt{text-align:right;padding-left:16px;border-left:1px solid var(--line)}\n"
"#n{display:block;font-size:24px;font-weight:600;line-height:1.15}\n"
"\n"
"/* Keys: Space, Backspace, Enter, like a keyboard row */\n"
".actions{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin-top:14px}\n"
".actions button{min-height:56px;flex-direction:column;gap:3px;line-height:1.2;border-radius:10px;box-shadow:0 2px 0 var(--line);font-weight:500}\n"
".actions button:active,.actions button.hit{transform:translateY(2px);box-shadow:none}\n"
".actions .pri{background:var(--ink);border-color:var(--ink);color:var(--bg);font-weight:600;box-shadow:0 2px 0 rgba(0,0,0,.35)}\n"
".actions .danger{color:var(--err)}\n"
"kbd{font:11px var(--mono);opacity:.6}\n"
"@media (hover:none){kbd{display:none}}\n"
"\n"
"/* Bottom compact tools: live rating (eval.js) & upstream Wi-Fi (NVS) */\n"
".extras{max-width:1240px;margin:0 auto;padding:0 24px 28px;display:flex;flex-direction:column;gap:10px}\n"
".extra{background:var(--panel);border:1px solid var(--line);border-radius:var(--r);padding:12px 16px}\n"
".erow{display:flex;flex-wrap:wrap;gap:8px;align-items:center}\n"
".chip{display:inline-flex;align-items:center;gap:6px;background:var(--sunk);border-radius:8px;padding:5px 10px;font-size:13px}\n"
"select,#ew,#wssid,#wpass{font:inherit;font-size:14px;background:var(--bg);color:var(--ink);border:1px solid var(--line);border-radius:6px;padding:5px 8px;min-height:34px}\n"
"#ew{width:8ch}#wssid,#wpass{width:17ch}\n"
".sm{min-height:34px;padding:5px 10px;font-size:13px}\n"
"#ed{background:var(--ok);border-color:var(--ok);color:#fff;font-weight:600}\n"
"#es{background:var(--err);border-color:var(--err);color:#fff;font-weight:600}\n"
"#edl{color:var(--ink);background:var(--sunk);border:1px solid var(--line);border-radius:8px;padding:6px 10px;font-size:13px;text-decoration:none}\n"
"#em,#wmsg{margin-top:6px;font-size:13px;color:var(--mute);white-space:pre-line}\n"
"details#wcfg summary{cursor:pointer;font-size:13px;color:var(--mute);list-style:none;display:flex;align-items:center;gap:8px;flex-wrap:wrap}\n"
"details#wcfg summary b{color:var(--ink)}#wlink{color:var(--ok);font-weight:600;text-decoration:none}\n"
"\n"
"/* Pop-up: the real model input, sent by the board after preprocessing */\n"
".modal{position:fixed;inset:0;z-index:10;display:grid;place-items:center;padding:16px;background:rgba(0,0,0,.7)}\n"
".mbox{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:14px 16px 16px;width:min(92vw,520px);line-height:1.4}\n"
".mhead{display:flex;align-items:flex-start;gap:12px;margin-bottom:12px}\n"
".mhead div{flex:1;display:flex;flex-direction:column;font-size:13px}\n"
".mhead span{color:var(--mute)}\n"
".mhead button{min-height:0;width:32px;height:32px;padding:0;font-size:20px;line-height:1;border-radius:8px}\n"
"#big{display:block;width:100%;aspect-ratio:1;image-rendering:pixelated;border-radius:8px;background:#000;filter:grayscale(1)}\n"
"#mf{margin-top:8px;font-size:12px;color:var(--mute)}\n"
"@media (prefers-reduced-motion:reduce){.caret{animation:none}.bar i{transition:none}}\n"
"\n"
"/* Tablet and phone: one column, the text on top, the keys fixed at the bottom for the thumb */\n"
"@media (max-width:860px){\n"
" .left{display:contents}\n"
" main{grid-template-columns:minmax(0,1fr);grid-template-rows:none;grid-template-areas:\"out\" \"seen\" \"cam\" \"tools\" \"modes\";gap:12px;padding:12px}\n"
" .extras{padding:0 12px calc(92px + env(safe-area-inset-bottom))}\n"
" .modes,.output,.seen{border-top:1px solid var(--line);border-radius:var(--r)}\n"
" .txt{max-height:calc(1.35em * 4)}\n"
" .top{padding:10px 12px}\n"
" h1 small{display:none}\n"
" .actions{position:fixed;left:0;right:0;bottom:0;z-index:3;margin:0;gap:6px;padding:8px 12px calc(10px + env(safe-area-inset-bottom));background:var(--bg);border-top:1px solid var(--line)}\n"
" .actions button{font-size:14px;min-height:52px;padding:6px 4px}\n"
" .viewer,.camtools{width:100%;max-width:560px;justify-self:center}\n"
" .tools{margin-left:0;width:100%}\n"
" .tools>*{flex:1 1 auto}\n"
"}\n"
"@media (max-width:420px){\n"
" .seg4{grid-template-columns:repeat(2,1fr)}\n"
" .seen{gap:12px}\n"
" .cnt{padding-left:12px}\n"
"}\n"
"</style></head><body>\n"
"<header class=\"top\">\n"
"<h1><svg class=\"mark\" viewBox=\"0 0 18 18\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"2.2\" stroke-linecap=\"square\" aria-hidden=\"true\"><path d=\"M2 7V2h5M11 2h5v5M16 11v5h-5M7 16H2v-5\"/></svg><span data-t=\"title\">Nhận diện ký hiệu tay</span><small>ESP32-S3</small></h1>\n"
"<div class=\"hd-r\">\n"
"<div class=\"status\" id=\"st\"><span class=\"dot\"></span><span id=\"s\">Đang kết nối</span></div>\n"
"<button class=\"theme\" id=\"th\" data-tt=\"theme\" title=\"Chế độ sáng/tối\" data-ta=\"theme\" aria-label=\"Chế độ sáng/tối\"><svg class=\"sun\" viewBox=\"0 0 16 16\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.6\" stroke-linecap=\"round\" aria-hidden=\"true\"><circle cx=\"8\" cy=\"8\" r=\"3\"/><path d=\"M8 1v1.5M8 13.5V15M1 8h1.5M13.5 8H15M3 3l1 1M12 12l1 1M3 13l1-1M12 4l1-1\"/></svg><svg class=\"moon\" viewBox=\"0 0 16 16\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.6\" stroke-linejoin=\"round\" aria-hidden=\"true\"><path d=\"M13.5 9.5A5.5 5.5 0 0 1 6.5 2.5a5.5 5.5 0 1 0 7 7z\"/></svg></button>\n"
"<div class=\"seg ui\" role=\"group\" data-ta=\"uiLang\" aria-label=\"Ngôn ngữ giao diện\"><button id=\"uv\" lang=\"vi\">VIE</button><button id=\"ue\" lang=\"en\">ENG</button></div>\n"
"</div>\n"
"</header>\n"
"<main>\n"
"<div class=\"left\">\n"
"<div class=\"viewer\"><img id=\"cam\" data-talt=\"camAlt\" alt=\"Hình từ camera của board\"><div id=\"box\" style=\"left:12.5%;top:0;width:75%;height:100%\"></div><div id=\"off\">Đang kết nối camera…</div><div class=\"hud\"><span class=\"rec\"></span><span>CAM</span><span class=\"num\"><span id=\"f\">-</span> fps</span></div></div>\n"
"\n"
"<section class=\"camtools\">\n"
"<div class=\"strip\">\n"
"<div class=\"inpw\"><canvas id=\"inp\" width=\"96\" height=\"96\"></canvas><button class=\"zoom\" id=\"zb\" data-tt=\"zoom\" title=\"Phóng to ảnh model nhận\" data-ta=\"zoom\" aria-label=\"Phóng to ảnh model nhận\"><svg viewBox=\"0 0 16 16\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.8\" stroke-linecap=\"round\" stroke-linejoin=\"round\" aria-hidden=\"true\"><path d=\"M10 2h4v4M6 14H2v-4M14 2 9.5 6.5M2 14l4.5-4.5\"/></svg></button></div>\n"
"<div class=\"meta\"><b data-t=\"mIn\">Model thấy</b><span data-t=\"mInD\">Phần trong khung vàng, 96×96 ảnh xám</span><span data-t=\"zoomHint\">Bấm ⤢ để xem ảnh thật từ board</span></div>\n"
"<div class=\"tools\">\n"
"<button id=\"cb\">Tắt camera</button>\n"
"<button id=\"vb\" data-tt=\"flipTip\" title=\"Mặc định giống lúc chụp dataset\">Lật dọc</button>\n"
"<button id=\"hb\" data-tt=\"flipTip\" title=\"Mặc định giống lúc chụp dataset\">Lật ngang</button>\n"
"</div>\n"
"</div>\n"
"<p class=\"notice\" id=\"vw\" hidden data-t=\"notice\">Đang thử hướng ảnh khác mặc định (khác lúc chụp dataset) nên model có thể nhận sai. Khởi động lại board sẽ về mặc định.</p>\n"
"</section>\n"
"</div>\n"
"\n"
"<section class=\"card modes\">\n"
"<div class=\"row\"><span class=\"label\" data-t=\"mode\">Chế độ nhập</span><span class=\"label\"><span data-t=\"voice\">Giọng đọc</span>: <b id=\"gv\">-</b></span></div>\n"
"<div class=\"seg seg4\" role=\"group\" data-ta=\"mode\" aria-label=\"Chế độ nhập\">\n"
"<button id=\"mo0\" data-c=\"m_num\" data-t=\"m0\">Số</button><button id=\"mo1\" data-c=\"m_telex\" data-t=\"m1\" data-tt=\"telexTip\" title=\"Tiếng Việt, gõ dấu kiểu Telex\">Telex</button><button id=\"mo2\" data-c=\"m_vi\" data-t=\"m2\">Tiếng Việt</button><button id=\"mo3\" data-c=\"m_en\" data-t=\"m3\">Tiếng Anh</button>\n"
"</div>\n"
"<div id=\"lg\" hidden><span class=\"label\" data-t=\"readNum\">Đọc số bằng</span>\n"
"<div class=\"seg seg2\" role=\"group\" data-ta=\"readNum\" aria-label=\"Đọc số bằng\"><button id=\"lv\" data-c=\"vi\" data-t=\"vi\">Tiếng Việt</button><button id=\"le\" data-c=\"en\" data-t=\"en\">Tiếng Anh</button></div>\n"
"</div>\n"
"</section>\n"
"\n"
"<section class=\"card output\" aria-live=\"polite\"><span class=\"label\" data-t=\"text\">Văn bản</span>\n"
"<p class=\"txt\"><span class=\"in\"><span id=\"t\"></span><span id=\"w\"></span><span class=\"caret\"></span><span id=\"ph\" data-t=\"ph\">Chưa có chữ. Đưa tay vào khung vàng để bắt đầu.</span></span></p>\n"
"</section>\n"
"\n"
"<section class=\"card seen\">\n"
"<b id=\"l\">–</b>\n"
"<div class=\"conf\"><div class=\"row\"><span class=\"label\"><span data-t=\"seeing\">Đang thấy</span><span id=\"lk\"></span></span><span id=\"p\" class=\"num\"></span></div><div class=\"bar\"><i id=\"pb\"></i></div></div>\n"
"<div class=\"cnt\"><span class=\"label\" data-t=\"got\">Đã nhận</span><b id=\"n\" class=\"num\">0</b><span class=\"label\" data-t=\"signs\">ký hiệu</span></div>\n"
"</section>\n"
"\n"
"<div class=\"actions\">\n"
"<button data-c=\"space\"><span data-t=\"space\">Cách</span><kbd>Space</kbd></button>\n"
"<button data-c=\"del\"><span data-t=\"del\">Xoá ký tự</span><kbd>⌫ Backspace</kbd></button>\n"
"<button data-c=\"ok\" class=\"pri\"><span data-t=\"ok\">Chốt từ</span><kbd>Enter ⏎</kbd></button>\n"
"<button data-c=\"clear\" class=\"danger\"><span data-t=\"clear\">Xoá hết</span></button>\n"
"</div>\n"
"</main>\n"
/* Rating of the recognition (app/web/eval.js) & collapsible upstream Wi-Fi config (NVS) */
"<div class=\"extras\">\n"
"<section class=\"extra\">\n"
"<div class=\"erow\"><span class=\"chip\">Đang thử: <select id=\"ex\"><option value=\"\">-</option></select></span>"
"<button class=\"sm\" id=\"en\" title=\"Ký hiệu chưa thử tiếp theo (phím N)\">Tiếp (N)</button>"
"<button class=\"sm\" id=\"ed\" disabled title=\"Phím D\">Đúng</button>"
"<button class=\"sm\" id=\"es\" disabled title=\"Phím S\">Sai</button>"
"<span class=\"chip num\">Đúng <b id=\"nd\">0</b> · Sai <b id=\"ns\">0</b> · <b id=\"ep\">0/0</b></span>"
"<button class=\"sm\" id=\"eu\" disabled title=\"Phím Z\">Bỏ lần cuối</button>"
"<input id=\"ew\" value=\"nguyen\" maxlength=\"48\" aria-label=\"Tên người thử\">"
"<button class=\"sm\" id=\"ez\" disabled>Xuất ZIP</button><a id=\"edl\" hidden>Tải ZIP</a></div>\n"
"<div id=\"em\">Chọn ký hiệu đang làm rồi bấm Đúng (D), Sai (S) hoặc Tiếp (N). Xuất ZIP tự kèm report.html.</div>\n"
"</section>\n"
"<details class=\"extra\" id=\"wcfg\"><summary>Wi-Fi ngoài (giữ Internet): <b id=\"wst\">chưa cài</b>"
"<a id=\"wlink\" hidden target=\"_blank\"></a></summary>\n"
"<div class=\"erow\" style=\"margin-top:8px\">"
"<input id=\"wssid\" maxlength=\"32\" placeholder=\"Tên Wi-Fi 2.4GHz\" autocomplete=\"off\">"
"<input id=\"wpass\" type=\"password\" maxlength=\"63\" placeholder=\"Mật khẩu (8-63 ký tự)\" autocomplete=\"off\">"
"<button class=\"sm\" onclick=\"wsave()\">Lưu &amp; nối</button>"
"<button class=\"sm\" onclick=\"wclr()\">Quên Wi-Fi</button></div>\n"
"<div id=\"wmsg\">Nhập Wi-Fi 2.4 GHz (nhà/hotspot). ESP tự nhớ vào NVS; mất mạng vẫn dự phòng tại 192.168.4.1.</div>\n"
"</details>\n"
"</div>\n"
"<div class=\"modal\" id=\"mdl\" hidden><div class=\"mbox\" role=\"dialog\" aria-modal=\"true\" aria-labelledby=\"mt\">\n"
"<div class=\"mhead\"><div><b id=\"mt\" data-t=\"mTitle\">Ảnh model nhận</b><span data-t=\"mDesc\">Ảnh thật từ board sau tiền xử lý, 96×96 ảnh xám</span></div>\n"
"<button id=\"mx\" data-ta=\"close\" aria-label=\"Đóng\">×</button></div>\n"
"<canvas id=\"big\" width=\"96\" height=\"96\"></canvas><div id=\"mf\" class=\"num\">&nbsp;</div>\n"
"</div></div>\n"
"<script>\n"
"const $=i=>document.getElementById(i);\n"
"/* Writes only when the value changed: less DOM work, and screen readers are not spammed every 300 ms */\n"
"function set(id,v){const e=$(id);v=String(v);if(e.textContent!==v)e.textContent=v}\n"
"function on_(id,v){const e=$(id);e.classList.toggle('on',v);e.setAttribute('aria-pressed',v)}\n"
"\n"
"/* Interface language (VIE/ENG in the header). Only the page text changes: the speech language of\n"
" * the board is chosen separately (Giọng đọc). The choice is kept in the browser. */\n"
"const T={vi:{title:'Nhận diện ký hiệu tay',uiLang:'Ngôn ngữ giao diện',theme:'Chuyển chế độ sáng/tối',\n"
" st_ready:'Sẵn sàng',st_boot:'Đang khởi động',st_camera:'Đang chờ camera',st_fault:'Lỗi: model không chạy',conn:'Đang kết nối',lost:'Mất kết nối',\n"
" camAlt:'Hình từ camera của board',camWait:'Đang kết nối camera…',camIsOff:'Camera đang tắt',camOff:'Tắt camera',camOn:'Bật camera',\n"
" mIn:'Model thấy',mInD:'Phần trong khung vàng, 96×96 ảnh xám',fps:'khung/giây',zoomHint:'Bấm ⤢ để xem ảnh thật từ board',refresh:'ảnh làm mới',notReal:'không phải 96×96: đây là ảnh mẫu trên PC',\n"
" vflip:'Lật dọc',hflip:'Lật ngang',on:'bật',off:'tắt',flipTip:'Mặc định giống lúc chụp dataset',zoom:'Phóng to ảnh model nhận',mTitle:'Ảnh model nhận',mDesc:'Ảnh thật từ board sau tiền xử lý, 96×96 ảnh xám',close:'Đóng',noSnap:'Chưa lấy được ảnh từ board',\n"
" notice:'Đang thử hướng ảnh khác mặc định (khác lúc chụp dataset) nên model có thể nhận sai. Khởi động lại board sẽ về mặc định.',\n"
" mode:'Chế độ nhập',voice:'Giọng đọc',m0:'Số',m1:'Telex',m2:'Tiếng Việt',m3:'Tiếng Anh',telexTip:'Tiếng Việt, gõ dấu kiểu Telex',\n"
" readNum:'Đọc số bằng',vi:'Tiếng Việt',en:'Tiếng Anh',\n"
" text:'Văn bản',ph:'Chưa có chữ. Đưa tay vào khung vàng để bắt đầu.',seeing:'Đang thấy',got:'Đã nhận',signs:'ký hiệu',\n"
" space:'Cách',del:'Xoá ký tự',ok:'Chốt từ',clear:'Xoá hết'},\n"
"en:{title:'Hand sign recognition',uiLang:'Interface language',theme:'Switch light/dark mode',\n"
" st_ready:'Ready',st_boot:'Starting',st_camera:'Waiting for camera',st_fault:'Error: model not running',conn:'Connecting',lost:'Disconnected',\n"
" camAlt:'Camera image from the board',camWait:'Connecting to camera…',camIsOff:'Camera is off',camOff:'Camera off',camOn:'Camera on',\n"
" mIn:'Model input',mInD:'Inside the yellow box, 96×96 grayscale',fps:'fps',zoomHint:'Press ⤢ to see the real image from the board',refresh:'image refresh',notReal:'not 96×96: this is the PC test image',\n"
" vflip:'Flip',hflip:'Mirror',on:'on',off:'off',flipTip:'Default matches how the dataset was captured',zoom:'Enlarge the model input',mTitle:'Model input',mDesc:'Real image from the board after preprocessing, 96×96 grayscale',close:'Close',noSnap:'No image from the board yet',\n"
" notice:'Trying an image orientation that differs from the dataset, so the model may misread signs. Restarting the board restores the default.',\n"
" mode:'Input mode',voice:'Voice',m0:'Numbers',m1:'Telex',m2:'Vietnamese',m3:'English',telexTip:'Vietnamese with Telex tone marks',\n"
" readNum:'Read numbers in',vi:'Vietnamese',en:'English',\n"
" text:'Text',ph:'No text yet. Hold your hand inside the yellow box to start.',seeing:'Seeing',got:'Accepted',signs:'signs',\n"
" space:'Add space',del:'Delete',ok:'Confirm',clear:'Clear all'}};\n"
"let UL='vi';try{if(localStorage.getItem('hsr-ui')=='en')UL='en'}catch(e){}\n"
"const QL=new URLSearchParams(location.search).get('lang');if(QL=='vi'||QL=='en')UL=QL;  // ?lang=en in a shared link\n"
"const L=k=>T[UL][k]||T.vi[k]||k;\n"
"function applyLang(){\n"
" document.documentElement.lang=UL;document.title=L('title');\n"
" document.querySelectorAll('[data-t]').forEach(e=>{e.textContent=L(e.dataset.t)});\n"
" document.querySelectorAll('[data-tt]').forEach(e=>{e.title=L(e.dataset.tt)});\n"
" document.querySelectorAll('[data-ta]').forEach(e=>e.setAttribute('aria-label',L(e.dataset.ta)));\n"
" document.querySelectorAll('[data-talt]').forEach(e=>{e.alt=L(e.dataset.talt)});\n"
" on_('uv',UL=='vi');on_('ue',UL=='en');camText();draw()}\n"
"/* Light/dark button: the choice is kept in the browser; without a choice the page follows the system */\n"
"const RT=document.documentElement,MQ=matchMedia('(prefers-color-scheme: dark)');\n"
"$('th').onclick=()=>{const t=RT.dataset.theme=='dark'?'light':'dark';RT.dataset.theme=t;try{localStorage.setItem('hsr-theme',t)}catch(e){}};\n"
"MQ.addEventListener&&MQ.addEventListener('change',e=>{let t=null;try{t=localStorage.getItem('hsr-theme')}catch(_){}if(!t)RT.dataset.theme=e.matches?'dark':'light'});\n"
"function setUL(x){UL=x;try{localStorage.setItem('hsr-ui',x)}catch(e){}applyLang()}\n"
"$('uv').onclick=()=>setUL('vi');$('ue').onclick=()=>setUL('en');\n"
"\n"
"function c(x){fetch('/cmd?c='+x,{method:'POST'}).catch(()=>{})}\n"
"document.querySelectorAll('[data-c]').forEach(b=>b.onclick=()=>c(b.dataset.c));\n"
"/* A mouse click must not leave focus on the button, or the next Space/Enter would press it again */\n"
"document.addEventListener('pointerup',e=>{const b=e.target.closest('button');if(b&&e.pointerType=='mouse')b.blur()});\n"
"\n"
"/* Keyboard on a laptop: Space = Cách, Backspace = Xoá ký tự, Enter = Chốt từ */\n"
"const KEY={' ':'space','Backspace':'del','Enter':'ok'};\n"
"document.addEventListener('keydown',e=>{\n"
" const k=KEY[e.key];if(!k||e.ctrlKey||e.metaKey||e.altKey||e.repeat)return;\n"
" if(!mdl.hidden)return;  // the pop-up is open: these keys must not type on the board\n"
" if(e.target.closest('input,select,textarea')||(e.target.closest('button,a')&&!e.target.closest('.actions')))return;\n"
" e.preventDefault();c(k);\n"
" const b=document.querySelector('.actions [data-c=\"'+k+'\"]');b.classList.add('hit');setTimeout(()=>b.classList.remove('hit'),120)});\n"
"\n"
"let VF=null,HM=null;\n"
"$('vb').onclick=()=>{if(VF!==null)c(VF?'vflip_off':'vflip_on')};\n"
"$('hb').onclick=()=>{if(HM!==null)c(HM?'hmirror_off':'hmirror_on')};\n"
"function flip(id,name,v,v0){set(id,L(name)+': '+L(v?'on':'off'));$(id).classList.toggle('changed',v!=v0)}\n"
"\n"
"/* S is the last /state document; draw() also runs when the interface language changes */\n"
"const CMD={KHOANG_TRANG:['␣','space'],XOA:['⌫','del'],XAC_NHAN:['⏎','ok']};\n"
"const ST={ready:'ok',boot:'wait',camera:'wait',fault:'err'};\n"
"let S=null,lost=false,evalState=()=>{};\n"
"function draw(){\n"
" if(lost||!S){set('s',L(lost?'lost':'conn'));$('st').className='status '+(lost?'err':'')}\n"
" else{set('s',ST[S.st]?L('st_'+S.st):(S.st||'-'));$('st').className='status '+(ST[S.st]||'')}\n"
" if(!S)return;const s=S;\n"
" set('f',s.fps);\n"
" VF=!!s.vf;HM=!!s.hm;flip('vb','vflip',s.vf,s.vf0);flip('hb','hflip',s.hm,s.hm0);\n"
" $('vw').hidden=s.vf==s.vf0&&s.hm==s.hm0;\n"
" for(let i=0;i<4;i++)on_('mo'+i,s.mi==i);\n"
" set('gv',L(s.lang=='en'?'en':'vi'));$('lg').hidden=s.mi!=0;\n"
" on_('lv',s.lang=='vi');on_('le',s.lang=='en');\n"
" set('t',s.text);set('w',s.word);$('ph').hidden=!!(s.text||s.word);\n"
" /* Control signs of the model are shown as the key they replace, with that key's name */\n"
" const g=CMD[s.last],x=g?g[0]:(s.last&&s.last!='NONE'?s.last:'–');\n"
" set('l',x);$('l').classList.toggle('cmd',!!g);$('l').classList.toggle('long',!g&&x.length>2);\n"
" set('lk',g?' · '+L(g[1]):'');set('p',s.last?s.pct+'%':'');$('pb').style.width=(s.last?s.pct:0)+'%';set('n',s.n);\n"
" const wl=$('wlink'),ws=$('wst');\n"
" if(s.wi==='ok'&&s.wip){ws.textContent='đã nối '+s.ws;wl.textContent='http://'+s.wip;wl.href='http://'+s.wip;wl.hidden=false;}\n"
" else if(s.wi==='conn'){ws.textContent='đang nối '+s.ws+'...';wl.hidden=true;}\n"
" else if(s.wi==='fail'){ws.textContent='không nối được '+s.ws;wl.hidden=true;}\n"
" else{ws.textContent='chưa cài';wl.hidden=true;}}\n"
"async function u(){try{const r=await fetch('/state');S=await r.json();lost=false}catch(e){S=null;lost=true}\n"
" if(S&&S.cam!==undefined)setCam(!!S.cam);draw();evalState();setTimeout(u,300)}\n"
"async function wpost(body,okMsg){const m=$('wmsg');m.textContent='Đang gửi...';try{\n"
" const r=await fetch('/wifi',{method:'POST',headers:{'Content-Type':'application/x-www-form-urlencoded'},body});\n"
" const j=await r.json();m.textContent=j.ok?okMsg:('Lỗi: '+(j.err||'không hợp lệ'));\n"
"}catch(e){m.textContent='Không gửi được tới board.';}}\n"
"function wsave(){const s=$('wssid').value.trim(),p=$('wpass').value;\n"
" if(!s){$('wmsg').textContent='Hãy nhập tên Wi-Fi.';return;}\n"
" if(p.length>0&&p.length<8){$('wmsg').textContent='Mật khẩu WPA2 cần 8-63 ký tự (hoặc để trống nếu mở).';return;}\n"
" $('wpass').value='';wpost('s='+encodeURIComponent(s)+'&p='+encodeURIComponent(p),'Đã lưu '+s+'. Đang kết nối...');}\n"
"function wclr(){$('wpass').value='';wpost('clear=1','Đã xóa Wi-Fi ngoài.');}\n"
"\n"
"/* Camera: MJPEG stream from port 81 (reconnects after an error). The yellow box is the square the\n"
" * model sees; the canvas copies that square at the model resolution, in gray, every 150 ms. */\n"
"let on=true;const im=$('cam'),cx=$('inp').getContext('2d');\n"
"const SRC=location.protocol+'//'+location.hostname+':81/stream';\n"
"function go(){im.src=SRC+'?t='+Date.now()}\n"
"function camText(){set('cb',L(on?'camOff':'camOn'));set('off',L(on?'camWait':'camIsOff'))}\n"
"im.onerror=()=>{if(on)setTimeout(go,1000)};\n"
"function setCam(v){if(v==on)return;on=v;camText();if(on)go();else im.src='data:,'}\n"
"/* The on/off state lives on the board (S.cam in /state), so every open page follows it. A board that\n"
" * does not send \"cam\" yet keeps the old behaviour: the button only affects this page. */\n"
"$('cb').onclick=()=>{const v=!on;if(S&&S.cam!==undefined)c(v?'cam_on':'cam_off');setCam(v)};\n"
"/* Pop-up: the real model input. While it is open, fetch /snap_model again as soon as the last one is\n"
" * drawn (never two requests at once, so the board is not flooded), at most about 4 per second.\n"
" * Nothing is fetched while it is closed. */\n"
"const mdl=$('mdl'),bx=$('big').getContext('2d');let busy=false,ok=0,t0=0;\n"
"async function snap(){if(mdl.hidden||busy)return;busy=true;\n"
" try{const r=await fetch('/snap_model?t='+Date.now(),{cache:'no-store'});if(!r.ok)throw 0;\n"
"  const bm=await createImageBitmap(await r.blob()),w=bm.width,h=bm.height,q=Math.min(w,h);\n"
"  bx.drawImage(bm,(w-q)/2,(h-q)/2,q,q,0,0,96,96);bm.close();\n"
"  ok++;const dt=(performance.now()-t0)/1000;set('mf',w+'×'+h+(w==96&&h==96?'':' ('+L('notReal')+')')+' · '+L('refresh')+' '+(ok/dt).toFixed(1)+' '+L('fps'))}\n"
" catch(e){set('mf',L('noSnap'))}\n"
" busy=false}\n"
"let back=null;\n"
"function openM(){mdl.hidden=false;ok=0;t0=performance.now();set('mf','\\u00a0');back=document.activeElement;$('mx').focus();snap()}\n"
"function closeM(){if(mdl.hidden)return;mdl.hidden=true;if(back)back.focus()}\n"
"$('zb').onclick=openM;$('mx').onclick=closeM;\n"
"mdl.onclick=e=>{if(e.target==mdl)closeM()};\n"
"document.addEventListener('keydown',e=>{if(e.key=='Escape')closeM()},true);\n"
"setInterval(snap,250);\n"
"setInterval(()=>{const w=im.naturalWidth,h=im.naturalHeight;$('off').hidden=!!(on&&w);if(!on||!w)return;\n"
" const q=Math.min(w,h),b=$('box').style;\n"
" b.left=(w-q)/2/w*100+'%';b.width=q/w*100+'%';b.top=(h-q)/2/h*100+'%';b.height=q/h*100+'%';\n"
" try{cx.drawImage(im,(w-q)/2,(h-q)/2,q,q,0,0,96,96)}catch(e){}},150);\n"
"\n"
"applyLang();u();go();\n"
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
  if (strcmp(cmd, "cam_on") == 0 || strcmp(cmd, "cam_off") == 0) {
    s_web_cam = (cmd[5] == 'n');  // "cam_o[n]" or "cam_o[f]f"
    return true;
  }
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
                     "\"n\":%u,\"fps\":%.1f,\"vf\":%d,\"vf0\":%d,\"hm\":%d,\"hm0\":%d,\"cam\":%d,"
                     "\"sq\":%" PRIu64 ",\"gen\":%" PRIu64 ",\"boot\":\"%08x\",\"wi\":\"%s\",\"ws\":%s,\"wip\":%s}",
                     s, t, w, m, v->mode_id, g, l, v->last_pct, v->accepted, (double)v->cam_fps,
                     (int)app_camera_get_vflip(), APP_CAMERA_VFLIP, (int)app_camera_get_hmirror(), APP_CAMERA_HMIRROR,
                     s_web_cam, v->seq, v->gen, (unsigned)eval_log_boot_id(),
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
