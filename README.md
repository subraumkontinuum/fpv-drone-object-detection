# FPV Drone Object Detection: YOLO on analog FPV video

![Python](https://img.shields.io/badge/python-3.9%2B-blue) ![OpenCV](https://img.shields.io/badge/OpenCV-4%20%7C%205-green) ![Models](https://img.shields.io/badge/models-YOLO11%20COCO%20%7C%20VisDrone-orange) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

Real-time **YOLO object detection on the analog video feed of an FPV drone**. Plug a 5.8 GHz USB-C (UVC/OTG) receiver such as the Skydroid into a laptop and get cars, people and vehicles detected, tracked and counted live: in the browser (WebGPU, no install) or in Python. Includes a VisDrone model trained on aerial footage.

![VisDrone detections on city traffic drone footage](docs/example-visdrone.gif)

▶ **[Watch the full 26 s example video](docs/example-visdrone.mp4)** (VisDrone model, cars, scooters and pedestrians from above)

<!-- VIDEO_PLAYER -->

## Screenshots

**Browser ground station**: plug in the receiver, open the page, done. VisDrone model, every object with its own ID.

![Browser ground station](docs/screenshot-web.png)

<table>
<tr>
<td width="62%" valign="top"><b>Python viewer</b> (<code>fpv_detect.py</code>): IDs on the boxes, unique counts per class top left, fps and inference time bottom left.<br><br><img src="docs/screenshot-python.jpg" alt="Python viewer"></td>
<td width="38%" valign="top"><b>Live panel</b>: fps, inference time, objects in view, signal state and the unique objects seen since start.<br><br><img src="docs/screenshot-live.png" alt="Live panel"></td>
</tr>
</table>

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

Three ways to use it:

| Path | Chain | When to use |
|---|---|---|
| **Browser app** | receiver → USB-C → laptop → Chrome/Edge | no install, all settings in the browser |
| **A: Python, direct USB** | receiver → USB-C → laptop → `fpv_detect.py` | headless, scripting, MJPEG stream to other devices |
| **B: phone relay** | receiver → USB-C OTG → Android phone → WiFi (RTSP or RTMP) → PC | PC stays at home or in the car, phone is the ground station |

## Browser app


`web/index.html` is a complete ground station that runs in Chrome or Edge: the receiver is opened as a camera (WebRTC) and YOLO11n runs in the page with ONNX Runtime Web (WebGPU, falls back to WASM on the CPU). Nothing is uploaded.

```bash
python download_model.py           # once, puts yolo11n.onnx in the repo root
python -m http.server 8000         # from the repo root
# open http://localhost:8000/web/
```

Camera access needs `http://localhost` or `https`, so open the page through the local server, not as a file.

In the page:

1. **Find** lists the cameras (allow camera access); the receiver is picked automatically if its name gives it away.
2. **Start** opens the feed and loads the model (or pick `yolo11n.onnx` under Model).
3. Adjust live: confidence, detect every N frames, class filter, no-signal check and threshold, brightness and contrast, boxes and stats overlay.
4. **Record** saves the annotated view as WebM, **Snapshot** a PNG, **Events** the detections as JSON lines.

Settings are remembered in the browser. Tested in headless Chrome with a recorded feed: ~370 ms per frame on WASM with one thread; WebGPU on a laptop GPU is much faster.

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

## Python setup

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
python fpv_detect.py --device 1 --http 8080                    # also watch on phone, tablet or Meta Quest: http://<laptop-ip>:8080/
python fpv_detect.py --device 1 --classes person,car,bicycle
python fpv_detect.py --device 1 --record flight.mp4 --record-raw raw.mp4 --events events.jsonl
python fpv_detect.py --device 1 --every 2                      # slower CPU
```

Press `q` in the window to quit; `Ctrl+C` headless.

## Watching the detection in a Meta Quest

The annotated feed can be shown in the Meta Quest browser, next to the pilot's direct FPV window (Meta Quest HDMI Link):

```
VTX ──► receiver 1 ─ OTG ─► Meta Quest 2: HDMI Link (pilot view, lowest delay)
    └─► receiver 2 ─ USB ─► laptop: fpv_detect.py --http 8080 ─ Wi-Fi ─► Quest browser (detection window)
```

1. Laptop and Quest on the **same Wi-Fi** (in the field: a phone hotspot both join).
2. On the laptop:

    ```bash
    python fpv_detect.py --device 1 --model visdrone --http 8080 --no-window
    ```

    The script prints the address, e.g. `Browser view (phone, PC, Meta Quest): http://192.168.1.23:8080/`.
3. **Windows:** allow Python through the firewall for *private networks* when asked (otherwise the Quest cannot connect).
4. In the Quest: open the **Browser**, enter the address, place the window next to the HDMI Link window.
5. Bandwidth or stutter: `--http-quality 50` (smaller JPEGs) or `--every 2` (detection every second frame).

**Delay:** each frame goes through capture, detection, JPEG and Wi-Fi, so expect roughly 100–200 ms more than the direct feed (measure it with a stopwatch in front of the camera). Fly with the direct HDMI Link view; the detection window is for watching. With only one receiver, the pilot view itself would come through this path and carry the full delay.

The stream serves each new frame as soon as it is ready (no fixed frame rate), and any number of viewers can connect: Quest, phones, other PCs.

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

## Example

Same footage, COCO model (left) vs. VisDrone model (right). VisDrone finds the scooters, cars
and pedestrians the COCO model misses from above:

![COCO vs VisDrone](docs/coco-vs-visdrone.jpg)

| | COCO (yolo11n) | VisDrone (yolo11m) |
|---|---|---|
| Detections (26 s clip, conf 0.35) | 504 | 11,702 |
| Motorbikes / scooters | 0 | 4,852 |
| Cars | 337 | 2,918 |
| People | 23 | 3,211 |
| False "boat" / "train" | 89 | 0 |
| Speed vs. yolo11n | 1x | ~7x slower |

Footage: "Royalty-Free 4K Drone Footage | City Traffic | No Copyright".

## Object tracking

Every detection is matched to the objects of the previous frames (IoU with motion prediction).
Each object gets an ID (`car #24`), and the HUD shows how many **unique** objects of each class
have been seen, so a car that stays in view for three seconds counts once, not 90 times.
On the city example the event log shrank from about 3,000 lines to 72 for the first 200 frames.

An object needs 3 detections in a row before it gets an ID; until then it is drawn with its
confidence. Tracking works best at 5+ detections per second; on very slow hardware objects
move too far between detections and get new IDs.

## Aerial model (VisDrone)

The default `yolo11n.onnx` is trained on COCO (everyday photos, objects seen from the side).
From a drone's view, especially straight down, it misses most cars and people.
A model fine-tuned on [VisDrone](https://github.com/VisDrone/VisDrone-Dataset) knows
the aerial view: pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, motor.

```bash
pip install ultralytics huggingface_hub
python get_visdrone_model.py            # writes visdrone.onnx (default: dronefreak/visdrone-yolov11m)
python fpv_detect.py --device 1 --model visdrone
```

- `--repo erbayat/yolov11n-visdrone` gives a smaller, faster but less accurate model.
- `--imgsz 960` helps with small objects but costs speed.
- In the browser app pick **Model → VisDrone**; it loads `visdrone.onnx` from the repo folder.
- Class names and input size are read from the model file, so any Ultralytics ONNX export works
  (`--weights my.onnx`, or the file picker in the browser).

Weights derive from Ultralytics YOLO (AGPL-3.0); the VisDrone dataset is for academic use.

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
| `--http PORT` | MJPEG browser stream (phone, PC, Meta Quest), prints the LAN address |
| `--http-quality Q` | JPEG quality of the stream, 30–95 (default 80) |
| `--no-window` | headless |
| `--record FILE` | annotated video |
| `--record-raw FILE` | raw video without overlays |
| `--events FILE` | event log as JSON lines: one `appear` and one `leave` line per object (`id`, `class`, `best_conf`, `bbox`, frames) |
| `--events-mode all` | log every single detection instead (`ts`, `frame`, `class`, `conf`, `bbox`) |
| `--no-track` | no object IDs, no unique counting |
| `--track-age N` | frames an object may be missing before it counts as gone (default 15) |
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
fpv-drone-object-detection/
├── web/index.html       # browser ground station (WebRTC + ONNX Runtime Web)
├── fpv_detect.py        # capture, signal check, YOLO11n, display/stream/record/log
├── download_model.py    # fetches yolo11n.onnx
├── labels.txt           # COCO 80 class names
├── requirements.txt
├── server.js            # optional RTMP relay for path B (node-media-server)
├── package.json
└── LICENSE
```

## License

Code: [MIT](LICENSE). The YOLO11n weights are not included; they come from Ultralytics under AGPL-3.0, so check their terms before using them commercially.
