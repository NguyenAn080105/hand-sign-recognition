#include "wifi_link.h"

#include <stdatomic.h>
#include <stdio.h>
#include <string.h>
#include "esp_check.h"
#include "esp_event.h"
#include "esp_log.h"
#include "esp_mac.h"
#include "esp_netif.h"
#include "esp_wifi.h"
#include "nvs_flash.h"

static const char *TAG = "wifi_link";

static bool s_running;
static char s_ip[16];
static char s_ssid[33];
static atomic_int s_clients;
static wifi_link_cb_t s_cb;
static void *s_ctx;

static void on_wifi_event(void *arg, esp_event_base_t base, int32_t id, void *data)
{
    if (base == WIFI_EVENT && id == WIFI_EVENT_AP_STACONNECTED) {
        const wifi_event_ap_staconnected_t *e = data;
        int n = atomic_fetch_add(&s_clients, 1) + 1;
        ESP_LOGI(TAG, "client joined: " MACSTR " (clients=%d)", MAC2STR(e->mac), n);
        if (s_cb) s_cb(WIFI_LINK_EV_CLIENT_JOINED, n, s_ctx);
    } else if (base == WIFI_EVENT && id == WIFI_EVENT_AP_STADISCONNECTED) {
        const wifi_event_ap_stadisconnected_t *e = data;
        int n = atomic_fetch_sub(&s_clients, 1) - 1;
        if (n < 0) { atomic_store(&s_clients, 0); n = 0; }
        ESP_LOGI(TAG, "client left: " MACSTR " reason=%d (clients=%d)", MAC2STR(e->mac), e->reason, n);
        if (s_cb) s_cb(WIFI_LINK_EV_CLIENT_LEFT, n, s_ctx);
    } else if (base == IP_EVENT && id == IP_EVENT_AP_STAIPASSIGNED) {
        const ip_event_ap_staipassigned_t *e = data;
        ESP_LOGI(TAG, "client got " IPSTR ", web page at http://%s", IP2STR(&e->ip), s_ip);
    }
}

static esp_err_t nvs_init(void)
{
    esp_err_t err = nvs_flash_init();
    if (err == ESP_ERR_NVS_NO_FREE_PAGES || err == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_LOGW(TAG, "NVS partition must be erased (%s)", esp_err_to_name(err));
        ESP_RETURN_ON_ERROR(nvs_flash_erase(), TAG, "nvs_flash_erase failed");
        err = nvs_flash_init();
    }
    return err;
}

/* Static AP address: stop the DHCP server, set the address, start it again. */
static esp_err_t set_ap_ip(esp_netif_t *ap, const char *ip)
{
    esp_netif_ip_info_t info = { 0 };
    ESP_RETURN_ON_ERROR(esp_netif_str_to_ip4(ip, &info.ip), TAG, "invalid AP IP '%s'", ip);
    info.gw = info.ip;
    esp_netif_set_ip4_addr(&info.netmask, 255, 255, 255, 0);
    esp_err_t err = esp_netif_dhcps_stop(ap);
    if (err != ESP_OK && err != ESP_ERR_ESP_NETIF_DHCP_ALREADY_STOPPED) return err;
    ESP_RETURN_ON_ERROR(esp_netif_set_ip_info(ap, &info), TAG, "esp_netif_set_ip_info failed");
    return esp_netif_dhcps_start(ap);
}

esp_err_t wifi_link_start(const wifi_link_config_t *cfg)
{
    ESP_RETURN_ON_FALSE(!s_running, ESP_ERR_INVALID_STATE, TAG, "already started");
    ESP_RETURN_ON_FALSE(cfg && cfg->ssid && cfg->password && cfg->ip, ESP_ERR_INVALID_ARG, TAG, "invalid config");
    const size_t ssid_len = strlen(cfg->ssid), pass_len = strlen(cfg->password);
    ESP_RETURN_ON_FALSE(ssid_len >= 1 && ssid_len <= 32, ESP_ERR_INVALID_ARG, TAG, "SSID must be 1..32 characters");
    ESP_RETURN_ON_FALSE(pass_len == 0 || (pass_len >= 8 && pass_len <= 63), ESP_ERR_INVALID_ARG, TAG,
                        "password must be 8..63 characters (or empty for an open network)");
    ESP_RETURN_ON_FALSE(cfg->channel >= 1 && cfg->channel <= 13, ESP_ERR_INVALID_ARG, TAG, "channel must be 1..13");

    ESP_RETURN_ON_ERROR(nvs_init(), TAG, "nvs_flash_init failed");
    ESP_RETURN_ON_ERROR(esp_netif_init(), TAG, "esp_netif_init failed");
    esp_err_t err = esp_event_loop_create_default();
    ESP_RETURN_ON_FALSE(err == ESP_OK || err == ESP_ERR_INVALID_STATE, err, TAG,   /* may already exist */
                        "esp_event_loop_create_default failed");

    esp_netif_t *ap = esp_netif_create_default_wifi_ap();
    ESP_RETURN_ON_FALSE(ap != NULL, ESP_FAIL, TAG, "failed to create the AP netif");
    ESP_RETURN_ON_ERROR(set_ap_ip(ap, cfg->ip), TAG, "failed to set the AP address");

    wifi_init_config_t init_cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_RETURN_ON_ERROR(esp_wifi_init(&init_cfg), TAG, "esp_wifi_init failed");
    ESP_RETURN_ON_ERROR(esp_event_handler_register(WIFI_EVENT, ESP_EVENT_ANY_ID, on_wifi_event, NULL), TAG,
                        "failed to register the WiFi event handler");
    ESP_RETURN_ON_ERROR(esp_event_handler_register(IP_EVENT, IP_EVENT_AP_STAIPASSIGNED, on_wifi_event, NULL), TAG,
                        "failed to register the IP event handler");

    wifi_config_t wc = { 0 };
    memcpy(wc.ap.ssid, cfg->ssid, ssid_len);
    wc.ap.ssid_len = (uint8_t)ssid_len;
    memcpy(wc.ap.password, cfg->password, pass_len);
    wc.ap.channel = cfg->channel;
    wc.ap.max_connection = cfg->max_clients < 1 ? 1 : (cfg->max_clients > 10 ? 10 : cfg->max_clients);
    wc.ap.authmode = pass_len ? WIFI_AUTH_WPA2_PSK : WIFI_AUTH_OPEN;
    wc.ap.pmf_cfg.required = false;

    ESP_RETURN_ON_ERROR(esp_wifi_set_storage(WIFI_STORAGE_RAM), TAG, "esp_wifi_set_storage failed");
    ESP_RETURN_ON_ERROR(esp_wifi_set_mode(WIFI_MODE_AP), TAG, "esp_wifi_set_mode failed");
    ESP_RETURN_ON_ERROR(esp_wifi_set_config(WIFI_IF_AP, &wc), TAG, "esp_wifi_set_config failed");
    ESP_RETURN_ON_ERROR(esp_wifi_start(), TAG, "esp_wifi_start failed");
    err = esp_wifi_set_max_tx_power(cfg->tx_power);
    if (err != ESP_OK) ESP_LOGW(TAG, "esp_wifi_set_max_tx_power(%d) failed: %s", cfg->tx_power, esp_err_to_name(err));

    s_cb = cfg->on_event;
    s_ctx = cfg->ctx;
    snprintf(s_ip, sizeof s_ip, "%s", cfg->ip);
    snprintf(s_ssid, sizeof s_ssid, "%s", cfg->ssid);
    s_running = true;
    ESP_LOGI(TAG, "access point up: ssid='%s' (%s) channel=%d, web page at http://%s",
             s_ssid, pass_len ? "WPA2" : "open", cfg->channel, s_ip);
    return ESP_OK;
}

bool wifi_link_running(void) { return s_running; }
const char *wifi_link_ip(void) { return s_ip; }
const char *wifi_link_ssid(void) { return s_ssid; }
int wifi_link_clients(void) { return atomic_load(&s_clients); }

void wifi_link_log_status(void)
{
    if (!s_running) {
        ESP_LOGW(TAG, "access point not running");
        return;
    }
    ESP_LOGI(TAG, "access point '%s' at http://%s, clients=%d", s_ssid, s_ip, wifi_link_clients());
}
