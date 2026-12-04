
#
# Application component of the hand sign recognition firmware.
#

set(app_priv_reqs console driver esp_driver_gpio esp_timer
    audio_player audio_tracks sd_audio wifi_link web_ui lcd_view espressif__esp-nn)

idf_component_register(
    SRCS
        "src/main.cc"
        "src/app_core.cc"
        "src/sign_filter.c"
        "src/gray_reduce.c"
        "src/image_provider.c"
        "src/app_text.c"
        "src/app_io.c"
        "src/app_selftest.c"
        "src/app_camera_esp.c"
        "src/esp_cli.c"

    PRIV_REQUIRES ${app_priv_reqs}
    INCLUDE_DIRS "inc")
