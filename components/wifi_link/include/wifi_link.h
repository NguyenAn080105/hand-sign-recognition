#pragma once
/*
 * WiFi link: the ESP32 runs its own access point (SoftAP) with a fixed IP, so the web page is
 * always at the same address and no router or hotspot is needed.
 *
 *     const wifi_link_config_t cfg = WIFI_LINK_DEFAULT_CONFIG("HandSign-ESP32", "handsign123");
 *     wifi_link_start(&cfg);          // web page at http://192.168.4.1
 *
 * Porting to AP+STA later (join an existing WiFi as well): only wifi_link.c changes. Add sta_ssid /
 * sta_password to the config, use WIFI_MODE_APSTA, create the STA netif and handle the STA events
 * with a reconnect back-off (a STA scan stops the AP for a moment, so never retry in a tight loop).
 * Pick an AP subnet that the upstream network does not use. The rest of the firmware only calls
 * the functions below and does not change.
 */
#include <stdbool.h>
#include <stdint.h>
#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    WIFI_LINK_EV_CLIENT_JOINED,   /* a phone/laptop connected to the AP */
    WIFI_LINK_EV_CLIENT_LEFT,
} wifi_link_event_t;

/* Called from the ESP-IDF event task: keep it short and non-blocking. */
typedef void (*wifi_link_cb_t)(wifi_link_event_t ev, int clients, void *ctx);

typedef struct {
    const char *ssid;           /* 1..32 characters */
    const char *password;       /* 8..63 characters (WPA2), or "" for an open network */
    const char *ip;             /* AP address, also gateway and DNS for the clients */
    uint8_t channel;            /* 1..13 */
    uint8_t max_clients;        /* 1..10 */
    int8_t tx_power;            /* units of 0.25 dBm, 8..84; lower = less supply droop */
    wifi_link_cb_t on_event;    /* optional */
    void *ctx;
} wifi_link_config_t;

#define WIFI_LINK_DEFAULT_CONFIG(s, p) {                                       \
    .ssid = (s), .password = (p), .ip = "192.168.4.1",                         \
    .channel = 6, .max_clients = 4, .tx_power = 60,                            \
    .on_event = NULL, .ctx = NULL,                                             \
}

/* Initializes NVS, netif, the event loop and WiFi, and starts the access point. */
esp_err_t   wifi_link_start(const wifi_link_config_t *cfg);
bool        wifi_link_running(void);
const char *wifi_link_ip(void);         /* "" until started */
const char *wifi_link_ssid(void);
int         wifi_link_clients(void);    /* stations connected to the AP */
void        wifi_link_log_status(void);

#ifdef __cplusplus
}
#endif
