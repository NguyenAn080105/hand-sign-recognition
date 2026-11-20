/* Nhom CE340.R11 – vao/ra cua san pham: loa MAX98357A (I2S), nut BOOT,
 * WiFi (vao hotspot laptop) va trang web hien thi chuoi.
 */
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

// ===== Cau hinh =====
#define APP_WIFI_SSID   "Iphone7"       // hotspot laptop (2.4 GHz)
#define APP_WIFI_PASS   "12345678Dk!"
#define APP_WIFI_TXPWR  60              // don vi 0.25 dBm: 60 = 15 dBm, giam sut nguon khi chay camera + WiFi
#define APP_I2S_BCLK    42              // MAX98357A BCLK
#define APP_I2S_WS      2               // MAX98357A LRC
#define APP_I2S_DOUT    41              // MAX98357A DIN
#define APP_BUTTON_GPIO 0               // nut BOOT (muc thap khi bam)

typedef enum {
  IO_CMD_NONE = 0,
  IO_CMD_SPACE,     // nut tren web: cach
  IO_CMD_DELETE,    // xoa 1 ky tu
  IO_CMD_CONFIRM,   // chot tu
  IO_CMD_CLEAR,     // xoa het
  IO_CMD_MODE,      // doi che do
} io_cmd_t;

typedef enum {
  SND_START = 0,    // khoi dong xong
  SND_KEY,          // nhan 1 ky tu
  SND_SPACE,
  SND_DELETE,
  SND_CONFIRM,
  SND_MODE,         // arg = so tieng bip (1, 2, 3 theo che do)
} io_sound_t;

void app_io_init(void);                 // goi 1 lan sau khi khoi tao camera
io_cmd_t app_io_get_cmd(void);          // lenh tu trang web, khong chan
int app_io_button_pressed(void);        // 1 khi vua bam nut BOOT
void app_io_sound(io_sound_t s, int arg);
void app_io_say(const char *label);     // de danh: doc ten ky tu/tu qua loa (chua co file am thanh)
const char *app_io_ip(void);            // "" khi chua co IP

// Cap nhat trang thai cho trang web
void app_io_publish(const char *text, const char *word, const char *mode,
                    const char *last, int last_pct, unsigned accepted);

#ifdef __cplusplus
}
#endif
