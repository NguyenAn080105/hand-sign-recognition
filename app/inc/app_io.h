/* Product I/O: MAX98357A speaker (I2S), BOOT button, WiFi (joins a hotspot)
 * and the web page that shows the text.
 */
#pragma once

#include <stdbool.h>
#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

// ===== Configuration =====
#define APP_WIFI_SSID   "Iphone7"       // hotspot SSID (2.4 GHz)
#define APP_WIFI_PASS   "12345678Dk!"
#define APP_WIFI_TXPWR  60              // units of 0.25 dBm: 60 = 15 dBm, limits supply droop while the camera and WiFi run
#define APP_I2S_BCLK    42              // MAX98357A BCLK
#define APP_I2S_WS      2               // MAX98357A LRC
#define APP_I2S_DOUT    41              // MAX98357A DIN
#define APP_BUTTON_GPIO 0               // BOOT button (active low)

typedef enum {
  IO_CMD_NONE = 0,
  IO_CMD_SPACE,     // web button: space
  IO_CMD_DELETE,    // delete one character
  IO_CMD_CONFIRM,   // confirm word
  IO_CMD_CLEAR,     // clear all
  IO_CMD_MODE,      // switch mode
} io_cmd_t;

typedef enum {
  SND_START = 0,    // startup finished
  SND_KEY,          // sign accepted
  SND_SPACE,
  SND_DELETE,
  SND_CONFIRM,
  SND_MODE,         // arg = number of beeps (1, 2, 3 by mode)
} io_sound_t;

// Brings up the button, speaker, WiFi and web server. The subsystems fail independently: a
// failure is logged, the remaining subsystems are still started and the first error is returned.
esp_err_t app_io_init(void);

io_cmd_t app_io_get_cmd(void);          // command from the web page, non-blocking
bool app_io_button_pressed(void);       // true when BOOT was just pressed
void app_io_sound(io_sound_t s, int arg);
void app_io_say(const char *label);     // reserved: speak the sign/word through the speaker (no audio clips yet)

bool app_io_wifi_connected(void);       // true while the station has an IP address
const char *app_io_ip(void);            // "" until an IP address is obtained
void app_io_log_link_status(void);      // logs WiFi link state (SSID, RSSI, IP) for supervision

// Update the state shown on the web page
void app_io_publish(const char *text, const char *word, const char *mode,
                    const char *last, int last_pct, unsigned accepted);

#ifdef __cplusplus
}
#endif
