
#
# Application component of the hand sign recognition firmware.
#

set(app_priv_reqs console driver esp_driver_gpio esp_driver_i2s
    esp_wifi esp_netif esp_event nvs_flash esp_http_server esp_timer)

idf_component_register(
    SRCS
        "src/main.cc"
        "src/app_core.cc"
        "src/image_provider.c"
        "src/app_text.c"
        "src/app_io.c"
        "src/app_camera_esp.c"
        "src/esp_cli.c"

    PRIV_REQUIRES ${app_priv_reqs}
    INCLUDE_DIRS "inc")
