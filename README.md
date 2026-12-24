# FPV UVC object detection

![Python](https://img.shields.io/badge/python-3.9%2B-blue) ![OpenCV](https://img.shields.io/badge/OpenCV-4%20%7C%205-green) ![YOLO11n](https://img.shields.io/badge/model-YOLO11n%20ONNX-orange) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

Real-time object detection on the **analog video feed of a custom FPV drone**, received by a 5.8 GHz USB-C (UVC/OTG) receiver.

It joins two projects:

- [fpv-5inch-build](https://github.com/subraumkontinuum/fpv-5inch-build): the drone, its analog camera, OSD and VTX
- [dji-drone-rtmp-object-detection](https://github.com/subraumkontinuum/dji-drone-rtmp-object-detection): the YOLO11n detection pipeline, browser stream, recording and event log

## How it works

```
HGLRC L2 camera -> Velox F7 SE (OSD) -> TBS Unify Pro32 --5.8 GHz--> Skydroid OTG receiver
                                                                          |
                                         USB-C, shows up as a webcam (UVC)
                                                                          v
                                               fpv_detect.py: YOLO11n on ONNX Runtime
                                               -> window | browser (MJPEG) | .mp4 | JSON lines
```

Two ways to get the feed to the PC:

| Path | Chain | When to use |
|---|---|---|
| **A: direct USB** (default) | receiver → USB-C → laptop | lowest latency, laptop in the field |
| **B: phone relay** | receiver → USB-C OTG → Android phone → WiFi (RTSP or RTMP) → PC | PC stays at home or in the car, phone is the ground station |

## What is new compared with the RTMP project

| Feature | Why |
|---|---|
| UVC capture with platform backend (DirectShow, V4L2, AVFoundation), MJPG, buffer size 1 | the receiver is a webcam, not a stream |
| Latest-frame reader thread | detection never queues up old frames, so latency stays low |
| Analog "NO SIGNAL" check (flat blue/black screen or static) | no false detections in snow when the link drops |
| `--list-devices` | find the receiver's device index |
| `--classes person,car` | only the classes you care about |
| `--every N` | detect every N frames, keep the display smooth on slow CPUs |
| `--record-raw` | keep the clean feed for later analysis |
| GPU providers picked up automatically (CUDA, DirectML) if installed | faster inference without code changes |
| Fixed COCO labels (`knife`, `scissors`) | the RTMP repo's `labels.txt` has two renamed entries |

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python download_model.py          # YOLO11n ONNX, ~11 MB
```

Optional GPU on Windows: `pip install onnxruntime-directml` instead of `onnxruntime`.

## Path A: receiver directly on the laptop

1. Power the drone (props off when testing on the bench), press the search button on the Skydroid until it shows the image.
2. Plug the Skydroid into the laptop with USB-C.
3. Find its device index:

```bash
python fpv_detect.py --list-devices
```

The built-in laptop camera is usually `0`, the receiver `1`. Unplug the receiver and run again if unsure.

4. Run:

```bash
python fpv_detect.py --device 1
python fpv_detect.py --device 1 --http 8080                    # also watch on phone/tablet: http://<laptop-ip>:8080/
python fpv_detect.py --device 1 --classes person,car,bicycle
python fpv_detect.py --device 1 --record flight.mp4 --record-raw raw.mp4 --events events.jsonl
python fpv_detect.py --device 1 --every 2                      # slower CPU
```

Press `q` in the window to quit; `Ctrl+C` headless.

## Path B: phone as ground station

An Android app such as **USB Camera** (ShenYao) reads the receiver over OTG and can serve it over WiFi.

**RTSP (no extra software on the PC):** start the app's IP camera server and use the RTSP address it shows:

```bash
python fpv_detect.py --source rtsp://<phone-ip>:<port>/<path>
```

**RTMP (same relay as the DJI project):** run the relay on the PC and set the app's live push target to it:

```bash
npm install
npm start                          # rtmp://<pc-ip>:1935/live
python fpv_detect.py --source rtmp://127.0.0.1:1935/live
```

Expect more latency on path B (encoding on the phone plus WiFi).

## Options

| Flag | Meaning |
|---|---|
| `--device N` | UVC device index of the receiver (default 1) |
| `--source URL/FILE` | RTSP/RTMP URL or a video file instead of a device |
| `--list-devices` | list video devices and exit |
| `--backend` | `dshow` (Windows default), `msmf`, `v4l2` (Linux default), `avf` (macOS default), `auto` |
| `--width`, `--height` | request a capture size, e.g. `--width 720 --height 480` |
| `--conf` | confidence threshold (default 0.45) |
| `--classes` | comma-separated class filter from `labels.txt` |
| `--every N` | run detection every N frames |
| `--threads N` | ONNX Runtime CPU threads (default: half the cores) |
| `--no-signal-check` | detect even on static |
| `--static-threshold` | neighbour-pixel correlation below this counts as static (default 0.85) |
| `--http PORT` | MJPEG browser stream |
| `--no-window` | headless |
| `--record FILE` | annotated video |
| `--record-raw FILE` | raw video without overlays |
| `--events FILE` | detections as JSON lines (`ts`, `frame`, `class`, `conf`, `bbox`) |
| `--reconnect S` | seconds between reconnect attempts after the receiver drops (default 2) |
| `--max-frames N` | stop after N frames |

Video files are processed frame by frame; live sources always use the newest frame.

## Performance

YOLO11n at 640×640 input took about 65 ms per frame on a 2-core cloud CPU during testing (~15 fps). A normal laptop CPU is faster; with `--every 2` the display stays smooth while detection runs on every second frame. Analog FPV is 720×480 (NTSC) or 720×576 (PAL) at most, so there is nothing to gain from higher input sizes.

## Notes and limits

- Analog video is noisy and interlaced. Expect lower confidence than on DJI digital video; small objects from altitude are hard.
- OSD text and symbols can occasionally trigger false detections; raise `--conf` or use `--classes`.
- The signal check is a heuristic. Tune `--static-threshold` if it flags good video (lower it) or misses static (raise it).
- Fly legally: VTX at 25 mW in the EU, spotter for FPV, see the build repo's regulations page.

## Project structure

```
fpv-uvc-object-detection/
├── fpv_detect.py        # capture, signal check, YOLO11n, display/stream/record/log
├── download_model.py    # fetches yolo11n.onnx
├── labels.txt           # COCO 80 class names
├── requirements.txt
├── server.js            # optional RTMP relay for path B (node-media-server)
├── package.json
└── LICENSE
```

## License

[MIT](LICENSE)
