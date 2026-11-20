
#
# Main component of TF Micro project 'person_detection'.
#

set(pd_priv_reqs console static_images spi_flash driver
    esp_wifi esp_netif esp_event nvs_flash esp_http_server esp_timer)
# gpio, i2s driver lives in its own component since IDF v5.3 (required on v6+)
if("${IDF_VERSION_MAJOR}.${IDF_VERSION_MINOR}" VERSION_GREATER_EQUAL "5.3")
    list(APPEND pd_priv_reqs esp_driver_gpio esp_driver_i2s)
endif()

idf_component_register(
    SRCS
        "src/image_provider.cc"
        "src/main.cc"
        "src/main_functions.cc"
        "src/app_text.c"
        "src/app_io.c"
        "src/esp_video_if.c"
        "src/app_camera_esp.c"
        "src/esp_cli.c"

    PRIV_REQUIRES ${pd_priv_reqs}
    INCLUDE_DIRS "inc")
