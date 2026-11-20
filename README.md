# Hand Sign Recognition (ESP32-S3)

Real-time hand sign recognition on an ESP32-S3 using TensorFlow Lite Micro.
A MobileNetV1 0.25 model (int8, 96x96 grayscale input, 38 classes) classifies each camera
frame. Recognized signs are assembled into text, with beeps as feedback and a web page that
shows the result.

## Features

- **Classes:** letters A-Y (no J, Z), digits 0-9, and the control signs `XAC_NHAN` (confirm word),
  `XOA` (delete), `KHOANG_TRANG` (space) and `NONE`.
- **Three input modes**, switched with the BOOT button: English letters, Vietnamese (Telex), digits.
  The ambiguous pairs V/2, W/6, O/0 and F/9 are resolved by the current mode.
- **Debouncing:** a sign is accepted once the same label is held with confidence >= 60% for >= 1 s.
- **Vietnamese Telex input** (`app_text.c`): tones with S F R X and digit 5, plus AA/EE/OO, AW/OW/UW, DD.
- **Speaker feedback:** beeps through a MAX98357A I2S amplifier.
- **Web page:** the board joins a WiFi hotspot and serves a page on port 80 with the live text and
  buttons for space, delete, confirm, clear and mode.

## Project layout

```
app/
  CMakeLists.txt, Kconfig.projbuild, idf_component.yml
  src/   main.cc (entry point), app_core.cc (inference + logic), image_provider.c (camera -> 96x96),
         app_camera_esp.c, app_io.c (speaker, button, WiFi, web), app_text.c (Telex), esp_cli.c
  inc/   headers, model_data.h (the exported TFLite model, labels and quantization parameters)
CMakeLists.txt, partitions.csv, sdkconfig.defaults, sdkconfig.defaults.esp32s3
```

## Hardware

- ESP32-S3 with 8 MB flash and octal PSRAM; camera pinout is selected in menuconfig
  (`Application Configuration -> Camera Configuration`, default ESP-S3-EYE).
- MAX98357A amplifier: BCLK = GPIO42, LRC = GPIO2, DIN = GPIO41 (see `app/inc/app_io.h`).
- BOOT button (GPIO0) switches the input mode.

## Configuration

Edit `app/inc/app_io.h`:

- `APP_WIFI_SSID`, `APP_WIFI_PASS`: the 2.4 GHz hotspot the board connects to.
- `APP_I2S_*`, `APP_BUTTON_GPIO`: speaker and button pins.

## Build and flash

Requires ESP-IDF v5.3. Components (esp-tflite-micro, esp32-camera) are fetched by the IDF
Component Manager.

```
idf.py set-target esp32s3
idf.py build
idf.py -p <PORT> flash monitor
```

Use `Ctrl+]` to exit the monitor.

## Logging

All firmware messages use the ESP-IDF logging API with one tag per module (`main`, `app_core`,
`camera`, `image_provider`, `app_io`, `esp_cli`), so the level can be filtered per module.
Every initialization step reports its result: success is logged at `I`, recoverable problems at
`W` and failures at `E` with the `esp_err_t` name.

At startup the log shows the model, buffers, camera, speaker, WiFi and web server status. At run
time it prints one `frame:` line per inference (top-2 labels with confidence, capture and inference
time), an event line for every accepted sign or command, and a supervision report every 15 s
(WiFi link, RSSI, IP and free heap). WiFi disconnects and camera capture failures are logged and
retried automatically; after 30 consecutive capture failures the camera is reinitialized.

## Serial console

The firmware also starts an ESP-IDF console with the diagnostic commands `mem-dump`,
`task-dump` and `cpu-dump`.

## Model

`app/inc/model_data.h` is exported from the training notebook (MobileNetV1 0.25, 96x96, int8).
To use a new model, replace this file; the class count, labels and input quantization are read
from it.

## License

Apache-2.0, see [LICENSE](LICENSE). The code is adapted from the
[esp-tflite-micro](https://github.com/espressif/esp-tflite-micro) `person_detection` example.
