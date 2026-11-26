# WiFi access point (SoftAP) with a fixed IP; structured so AP+STA can be added in wifi_link.c only.
idf_component_register(SRCS "wifi_link.c"
                       INCLUDE_DIRS "include"
                       REQUIRES esp_common
                       PRIV_REQUIRES esp_wifi esp_netif esp_event nvs_flash)
