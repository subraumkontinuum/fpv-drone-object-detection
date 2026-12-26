#!/usr/bin/env python3
"""Real-time object detection on an analog FPV feed received by a USB (UVC) 5.8 GHz receiver.

Signal chain:
    FPV camera -> FC (OSD) -> analog VTX --5.8 GHz--> Skydroid OTG receiver --USB-C--> PC -> this script

The receiver shows up as an ordinary webcam. This script grabs the newest frame in a
background thread (so detection never adds lag), detects "no signal" on analog static,
runs YOLO11n via ONNX Runtime and shows/streams/records the annotated video.

Examples:
    python fpv_detect.py --list-devices          # find the receiver's index
    python fpv_detect.py --device 1              # live view with detection
    python fpv_detect.py --device 1 --http 8080  # watch in a browser on the LAN
    python fpv_detect.py --device 1 --classes person,car --record flight.mp4 --events events.jsonl
    python fpv_detect.py --source rtmp://127.0.0.1:1935/live   # phone relays the feed via RTMP
    python fpv_detect.py --device 1 --model visdrone           # model trained on aerial footage
"""
import argparse
import ast
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

MODELS = {"coco": "yolo11n.onnx", "visdrone": "visdrone.onnx"}

BACKENDS = {
    "auto": None,
    "dshow": getattr(cv2, "CAP_DSHOW", None),   # Windows, usually lowest latency
    "msmf": getattr(cv2, "CAP_MSMF", None),     # Windows Media Foundation
    "v4l2": getattr(cv2, "CAP_V4L2", None),     # Linux
    "avf": getattr(cv2, "CAP_AVFOUNDATION", None),  # macOS
}


# ---------------------------------------------------------------- capture

def default_backend():
    if sys.platform.startswith("win"):
        return "dshow"
    if sys.platform.startswith("linux"):
        return "v4l2"
    if sys.platform == "darwin":
        return "avf"
    return "auto"


def open_capture(source, backend, width=0, height=0, fps=0):
    """Open a UVC device (int) or a URL/file (str)."""
    api = BACKENDS.get(backend)
    if isinstance(source, int) and api is not None:
        cap = cv2.VideoCapture(source, api)
    else:
        cap = cv2.VideoCapture(source)
    if isinstance(source, int):
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        if width:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if fps:
            cap.set(cv2.CAP_PROP_FPS, fps)
    return cap


def list_devices(backend, max_index=8):
    print(f"Probing video devices 0..{max_index - 1} (backend: {backend}) ...")
    found = 0
    for i in range(max_index):
        cap = open_capture(i, backend)
        if cap.isOpened():
            ok, frame = cap.read()
            if ok and frame is not None:
                h, w = frame.shape[:2]
                print(f"  [{i}] {w}x{h}")
                found += 1
        cap.release()
    if not found:
        print("  no devices found - is the receiver plugged in?")
    print("Tip: unplug the receiver and run again; the index that disappears is the receiver.")


class LatestFrameReader:
    """Reads frames in a thread and keeps only the newest one.

    Detection is slower than the camera, so reading in the main loop would queue up
    old frames and add seconds of latency. Here the main loop always gets the latest frame.
    """

    def __init__(self, open_fn, reconnect=2.0, sequential=False):
        self.open_fn = open_fn
        self.reconnect = reconnect
        self.sequential = sequential          # files: hand over every frame, drop nothing
        self.taken = threading.Event()
        self.taken.set()
        self.lock = threading.Lock()
        self.frame = None
        self.seq = 0
        self.alive = True
        self.connected = False
        self.cap = open_fn()
        fps = self.cap.get(cv2.CAP_PROP_FPS) if self.cap is not None else 0
        self.fps = fps if 1 <= fps <= 240 else 0
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while self.alive:
            if self.cap is None or not self.cap.isOpened():
                self.connected = False
                if self.reconnect <= 0:
                    self.alive = False
                    break
                time.sleep(self.reconnect)
                self.cap = self.open_fn()
                continue
            if self.sequential:
                self.taken.wait()
                self.taken.clear()
            ok, frame = self.cap.read()
            if not ok or frame is None:
                self.connected = False
                self.cap.release()
                self.cap = None
                continue
            self.connected = True
            with self.lock:
                self.frame = frame
                self.seq += 1

    def latest(self):
        with self.lock:
            out = self.seq, (None if self.frame is None else self.frame.copy())
        if self.sequential and out[1] is not None:
            self.taken.set()
        return out

    def stop(self):
        self.alive = False
        self.taken.set()
        if self.cap is not None:
            self.cap.release()


# ---------------------------------------------------------------- analog signal check

def signal_quality(frame, min_corr=0.85):
    """Rough analog signal check.

    Returns (ok, reason). A lost analog link shows either a flat colour (the receiver's
    blue/black screen) or static. Real images have strongly correlated neighbouring
    pixels (> 0.9); static does not (< 0.8).
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if float(cv2.resize(gray, (160, 120)).std()) < 6:
        return False, "flat image"
    h, w = gray.shape
    crop = gray[h // 4:3 * h // 4, w // 4:3 * w // 4].astype(np.float32)  # centre, skips OSD at the edges
    a, b = crop[:, :-1].ravel(), crop[:, 1:].ravel()
    a, b = a - a.mean(), b - b.mean()
    corr = float((a * b).mean() / max(1e-6, a.std() * b.std()))
    if corr < min_corr:
        return False, "static"
    return True, ""


# ---------------------------------------------------------------- model

def load_labels(path):
    with open(path, "rt") as f:
        return [l.strip() for l in f if l.strip()]


class YoloModel:
    """YOLO11n via ONNX Runtime (download with download_model.py)."""

    def __init__(self, weights, input_size=640, threads=0):
        try:
            import onnxruntime as ort
        except ImportError:
            sys.exit("YOLO needs onnxruntime: pip install onnxruntime")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads or max(1, (os.cpu_count() or 4) // 2)
        providers = [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider")
                     if p in ort.get_available_providers()]
        self.sess = ort.InferenceSession(weights, sess_options=opts, providers=providers)
        self.input_name = self.sess.get_inputs()[0].name
        self.provider = self.sess.get_providers()[0]
        # Ultralytics exports carry class names and input size as metadata
        meta = self.sess.get_modelmeta().custom_metadata_map
        self.names = None
        try:
            names = ast.literal_eval(meta.get("names", ""))
            self.names = [names[i] for i in sorted(names)]
        except (ValueError, SyntaxError, TypeError, KeyError):
            pass
        try:
            self.size = int(ast.literal_eval(meta.get("imgsz", ""))[0])
        except (ValueError, SyntaxError, TypeError, IndexError):
            shape = self.sess.get_inputs()[0].shape
            self.size = shape[2] if isinstance(shape[2], int) else input_size
        self.description = meta.get("description", "")

    def detect(self, frame, conf, allowed=None):
        ih, iw = frame.shape[:2]
        s = min(self.size / ih, self.size / iw)
        nw, nh = int(iw * s), int(ih * s)
        dx, dy = (self.size - nw) // 2, (self.size - nh) // 2
        canvas = np.full((self.size, self.size, 3), 114, np.uint8)
        canvas[dy:dy + nh, dx:dx + nw] = cv2.resize(frame, (nw, nh))
        blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0, (self.size, self.size), swapRB=True)
        pred = self.sess.run(None, {self.input_name: blob.astype(np.float32)})[0][0].T  # (8400, 84)

        scores_all = pred[:, 4:]
        cls = scores_all.argmax(axis=1)
        score = scores_all[np.arange(len(cls)), cls]
        keep = score >= conf
        if allowed is not None:
            keep &= np.isin(cls, list(allowed))
        if not keep.any():
            return []
        p, cls, score = pred[keep], cls[keep], score[keep]
        cx, cy, w, h = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
        x = (cx - w / 2 - dx) / s
        y = (cy - h / 2 - dy) / s
        boxes = np.stack([np.maximum(0, x), np.maximum(0, y), w / s, h / s], axis=1)
        idx = cv2.dnn.NMSBoxes(boxes.tolist(), score.tolist(), conf, 0.45)
        out = []
        for i in np.array(idx).flatten():
            bx, by, bw, bh = boxes[i]
            out.append((int(bx), int(by), int(bw), int(bh), int(cls[i]), float(score[i])))
        return out


# ---------------------------------------------------------------- tracking

def iou_matrix(a, b):
    """IoU between box lists in (x, y, w, h) form."""
    a = np.asarray(a, np.float32)[:, None, :]
    b = np.asarray(b, np.float32)[None, :, :]
    x1 = np.maximum(a[..., 0], b[..., 0])
    y1 = np.maximum(a[..., 1], b[..., 1])
    x2 = np.minimum(a[..., 0] + a[..., 2], b[..., 0] + b[..., 2])
    y2 = np.minimum(a[..., 1] + a[..., 3], b[..., 1] + b[..., 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    union = a[..., 2] * a[..., 3] + b[..., 2] * b[..., 3] - inter
    return inter / np.maximum(union, 1e-6)


class Track:
    __slots__ = ("id", "cls", "box", "vel", "conf", "best", "hits", "missed", "first", "last", "confirmed")

    def __init__(self, tid, det, frame_no):
        x, y, w, h, ci, c = det
        self.id, self.cls, self.box = tid, ci, np.array([x, y, w, h], np.float32)
        self.vel = np.zeros(2, np.float32)
        self.conf = self.best = c
        self.hits, self.missed = 1, 0
        self.first = self.last = frame_no
        self.confirmed = False

    def predicted(self):
        b = self.box.copy()
        b[:2] += self.vel * (self.missed + 1)
        return b


class Tracker:
    """Greedy IoU tracker with constant-velocity prediction.

    Gives each object an ID across frames, so a car seen for 3 seconds counts once
    instead of 90 times. A track is confirmed after `min_hits` detections and closed
    after `max_age` frames without a match.
    """

    def __init__(self, iou=0.3, max_age=15, min_hits=3):
        self.iou, self.max_age, self.min_hits = iou, max_age, min_hits
        self.tracks, self.next_id = [], 1
        self.totals = {}

    def update(self, dets, frame_no):
        """Returns (visible confirmed tracks, newly confirmed tracks, closed tracks)."""
        new, closed = [], []
        unmatched = list(range(len(dets)))
        if self.tracks and dets:
            m = iou_matrix([t.predicted() for t in self.tracks], [d[:4] for d in dets])
            same = np.array([[t.cls == d[4] for d in dets] for t in self.tracks])
            m = np.where(same, m, 0)
            used_t, used_d = set(), set()
            for ti, di in zip(*np.unravel_index(np.argsort(-m, axis=None), m.shape)):
                if m[ti, di] < self.iou:
                    break
                if ti in used_t or di in used_d:
                    continue
                used_t.add(ti)
                used_d.add(di)
                t, d = self.tracks[ti], dets[di]
                nb = np.array(d[:4], np.float32)
                step = max(1, frame_no - t.last)
                t.vel = 0.6 * t.vel + 0.4 * (nb[:2] - t.box[:2]) / step
                t.box, t.conf = nb, d[5]
                t.best = max(t.best, d[5])
                t.hits += 1
                t.missed = 0
                t.last = frame_no
                if not t.confirmed and t.hits >= self.min_hits:
                    t.confirmed = True
                    new.append(t)
            unmatched = [i for i in range(len(dets)) if i not in used_d]
        for t in self.tracks:
            if t.last != frame_no:
                t.missed += 1
        for di in unmatched:
            t = Track(self.next_id, dets[di], frame_no)
            self.next_id += 1
            if self.min_hits <= 1:
                t.confirmed = True
                new.append(t)
            self.tracks.append(t)
        keep = []
        for t in self.tracks:
            if t.missed > self.max_age:
                if t.confirmed:
                    closed.append(t)
            else:
                keep.append(t)
        self.tracks = keep
        for t in new:
            self.totals[t.cls] = self.totals.get(t.cls, 0) + 1
        # every current detection is drawn; only confirmed tracks carry an ID
        visible = [t for t in self.tracks if t.missed == 0]
        return visible, new, closed

    def close_all(self):
        closed = [t for t in self.tracks if t.confirmed]
        self.tracks = []
        return closed


# ---------------------------------------------------------------- drawing

def color_for(ci):
    rng = np.random.default_rng(ci * 7 + 3)
    return tuple(int(c) for c in rng.integers(80, 256, 3))


def draw_detections(frame, dets, labels, ids=None):
    for k, (x, y, w, h, ci, conf) in enumerate(dets):
        col = color_for(ci)
        cv2.rectangle(frame, (x, y), (x + w, y + h), col, 2)
        name = labels[ci] if 0 <= ci < len(labels) else ci
        text = f"{name} #{ids[k]}" if ids and ids[k] else f"{name} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x, max(0, y - th - 6)), (x + tw + 6, y), col, -1)
        cv2.putText(frame, text, (x + 3, max(th, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)


def draw_hud(frame, fps, infer_ms, n_dets, signal_ok, reason, totals=None, labels=None):
    line = f"{fps:4.1f} fps | infer {infer_ms:4.0f} ms | {n_dets} obj"
    for col, th in (((0, 0, 0), 3), ((255, 255, 255), 1)):
        cv2.putText(frame, line, (10, frame.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, th)
    if totals:
        rows = sorted(totals.items(), key=lambda kv: -kv[1])[:8]
        for i, (ci, cnt) in enumerate(rows):
            text = f"{labels[ci]}: {cnt}"
            y = 22 + i * 20
            for col, th in (((0, 0, 0), 3), (color_for(ci), 1)):
                cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, th)
    if not signal_ok:
        msg = f"NO SIGNAL ({reason})"
        (tw, _), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
        x = (frame.shape[1] - tw) // 2
        cv2.putText(frame, msg, (x, frame.shape[0] // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5)
        cv2.putText(frame, msg, (x, frame.shape[0] // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)


# ---------------------------------------------------------------- browser stream

class MjpegServer:
    """Serves the latest annotated frame as MJPEG plus a minimal viewer page.

    Each client gets a frame as soon as a new one is published (no fixed rate),
    which keeps the delay low for viewers such as the Meta Quest browser.
    """

    def __init__(self, port, quality=80):
        self.cond = threading.Condition()
        self.jpeg = None
        self.seq = 0
        self.quality = quality
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path.startswith("/stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.send_header("Cache-Control", "no-cache, no-store")
                    self.send_header("Pragma", "no-cache")
                    self.end_headers()
                    last = -1
                    try:
                        while True:
                            with outer.cond:
                                outer.cond.wait_for(lambda: outer.seq != last, timeout=2.0)
                                img, last = outer.jpeg, outer.seq
                            if img:
                                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                                 + str(len(img)).encode() + b"\r\n\r\n" + img + b"\r\n")
                                self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                        pass
                    return
                body = (b"<!doctype html><meta name='viewport' content='width=device-width,initial-scale=1'>"
                        b"<title>FPV detection</title>"
                        b"<body style='margin:0;background:#000'>"
                        b"<img src='/stream' alt='FPV detection stream' "
                        b"style='width:100vw;height:100vh;object-fit:contain'></body>")
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        self.httpd = ThreadingHTTPServer(("0.0.0.0", port), Handler)
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        for ip in local_ips():
            print(f"Browser view (phone, PC, Meta Quest): http://{ip}:{port}/")

    def publish(self, frame):
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        if ok:
            with self.cond:
                self.jpeg = buf.tobytes()
                self.seq += 1
                self.cond.notify_all()

    def stop(self):
        self.httpd.shutdown()


def local_ips():
    """LAN addresses of this machine, for the viewer URL (falls back to a placeholder)."""
    import socket
    ips = set()
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("192.0.2.1", 9))  # no packet is sent; only picks the outgoing interface
        ips.add(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    ips = sorted(ip for ip in ips if not ip.startswith("127."))
    return ips or ["<this-pc>"]


# ---------------------------------------------------------------- main

def parse_args():
    ap = argparse.ArgumentParser(description="Object detection on an analog FPV feed via a UVC receiver")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--device", type=int, default=None, help="UVC device index of the receiver (default 1)")
    src.add_argument("--source", help="URL or file instead of a device, e.g. rtmp://127.0.0.1:1935/live")
    ap.add_argument("--list-devices", action="store_true", help="list video devices and exit")
    ap.add_argument("--backend", choices=list(BACKENDS), default=default_backend())
    ap.add_argument("--width", type=int, default=0, help="request capture width (e.g. 720)")
    ap.add_argument("--height", type=int, default=0, help="request capture height (e.g. 480)")
    ap.add_argument("--model", choices=list(MODELS), default="coco",
                    help="coco = everyday objects (yolo11n.onnx); visdrone = aerial view (visdrone.onnx)")
    ap.add_argument("--weights", help="path to any YOLO ONNX model (overrides --model)")
    ap.add_argument("--labels", help="class names file; default: names stored in the model, else labels.txt")
    ap.add_argument("--conf", type=float, default=0.45, help="confidence threshold")
    ap.add_argument("--classes", help="only these classes, comma separated (e.g. person,car)")
    ap.add_argument("--every", type=int, default=1, help="run detection every N frames, reuse boxes between")
    ap.add_argument("--threads", type=int, default=0, help="ONNX Runtime CPU threads (0 = half the cores)")
    ap.add_argument("--no-signal-check", action="store_true", help="always run detection, even on static")
    ap.add_argument("--static-threshold", type=float, default=0.85,
                    help="neighbour-pixel correlation below this counts as static (0..1)")
    ap.add_argument("--http", type=int, metavar="PORT", help="serve the annotated feed as MJPEG (browser, phone, Meta Quest)")
    ap.add_argument("--http-quality", type=int, default=80, metavar="Q", help="JPEG quality of the stream, 30-95 (lower = less bandwidth)")
    ap.add_argument("--no-window", action="store_true", help="no OpenCV window (headless)")
    ap.add_argument("--record", metavar="FILE", help="write annotated video (.mp4)")
    ap.add_argument("--record-raw", metavar="FILE", help="write the raw feed without overlays (.mp4)")
    ap.add_argument("--events", metavar="FILE", help="append events as JSON lines")
    ap.add_argument("--events-mode", choices=["tracks", "all"], default="tracks",
                    help="tracks = one 'appear' and one 'leave' line per object; all = every detection")
    ap.add_argument("--no-track", action="store_true", help="disable object IDs and unique counting")
    ap.add_argument("--track-age", type=int, default=15,
                    help="frames an object may be missing before its track closes")
    ap.add_argument("--reconnect", type=float, default=2.0, help="seconds between reconnect attempts")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after N processed frames")
    return ap.parse_args()


def main():
    a = parse_args()
    if a.list_devices:
        list_devices(a.backend)
        return

    weights = a.weights or MODELS[a.model]
    if not os.path.exists(weights):
        hint = "python download_model.py" if a.model == "coco" else "python get_visdrone_model.py"
        sys.exit(f"Missing {weights} - run: {hint}")
    model = YoloModel(weights, threads=a.threads)
    if a.labels:
        labels = load_labels(a.labels)
    elif model.names:
        labels = model.names
    else:
        labels = load_labels("labels.txt")
    print(f"Model: {weights} on {model.provider}, {len(labels)} classes, input {model.size}px")
    allowed = None
    if a.classes:
        names = [c.strip() for c in a.classes.split(",") if c.strip()]
        unknown = [n for n in names if n not in labels]
        if unknown:
            sys.exit(f"Unknown classes: {', '.join(unknown)}. This model knows: {', '.join(labels)}")
        allowed = {labels.index(n) for n in names}


    source = a.source if a.source else (a.device if a.device is not None else 1)
    is_file = isinstance(source, str) and os.path.exists(source)
    reader = LatestFrameReader(lambda: open_capture(source, a.backend, a.width, a.height),
                               reconnect=0 if is_file else a.reconnect, sequential=is_file)
    print(f"Source: {source}" + ("" if isinstance(source, str) else f" (backend {a.backend})"))

    server = MjpegServer(a.http, max(30, min(95, a.http_quality))) if a.http else None
    show = not a.no_window and (not sys.platform.startswith("linux") or os.environ.get("DISPLAY"))
    events = open(a.events, "a") if a.events else None
    writer = raw_writer = None

    tracker = None if a.no_track else Tracker(max_age=a.track_age * max(1, a.every))
    src_fps = reader.fps if is_file and reader.fps else 30

    def log(obj):
        if events:
            events.write(json.dumps(obj) + "\n")

    def log_track(kind, t):
        x, y, w, h = (int(v) for v in t.box)
        log({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "event": kind, "id": t.id,
             "class": labels[t.cls], "frame": n, "first_frame": t.first, "last_frame": t.last,
             "best_conf": round(float(t.best), 3), "bbox": [x, y, w, h]})

    last_seq, n, dets, ids = 0, 0, [], None
    fps, infer_ms, t_prev = 0.0, 0.0, time.time()
    try:
        while reader.alive or reader.seq > last_seq:
            seq, frame = reader.latest()
            if frame is None or seq == last_seq:
                if not reader.alive and seq == last_seq:
                    break
                time.sleep(0.002)
                continue
            last_seq = seq
            n += 1

            if a.record_raw:
                if raw_writer is None:
                    h, w = frame.shape[:2]
                    raw_writer = cv2.VideoWriter(a.record_raw, cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (w, h))
                raw_writer.write(frame)

            ok, reason = (True, "") if a.no_signal_check else signal_quality(frame, a.static_threshold)
            if not ok:
                dets, ids = [], None
            elif n % max(1, a.every) == 0 or n == 1:
                t0 = time.perf_counter()
                raw = model.detect(frame, a.conf, allowed)
                infer_ms = 0.8 * infer_ms + 0.2 * (time.perf_counter() - t0) * 1000 if infer_ms else \
                    (time.perf_counter() - t0) * 1000
                if a.events_mode == "all" and raw:
                    ts = time.strftime("%Y-%m-%dT%H:%M:%S")
                    for x, y, w, h, ci, c in raw:
                        log({"ts": ts, "frame": n, "class": labels[ci], "conf": round(c, 3),
                             "bbox": [x, y, w, h]})
                if tracker:
                    visible, new, closed = tracker.update(raw, n)
                    dets = [(*(int(v) for v in t.box), t.cls, t.conf) for t in visible]
                    ids = [t.id if t.confirmed else 0 for t in visible]
                    if a.events_mode == "tracks":
                        for t in new:
                            log_track("appear", t)
                        for t in closed:
                            log_track("leave", t)
                else:
                    dets, ids = raw, None

            now = time.time()
            inst = 1 / max(1e-6, now - t_prev)
            fps = 0.9 * fps + 0.1 * inst if fps else inst
            t_prev = now

            draw_detections(frame, dets, labels, ids)
            draw_hud(frame, fps, infer_ms, len(dets), ok, reason,
                     tracker.totals if tracker else None, labels)

            if a.record:
                if writer is None:
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(a.record, cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (w, h))
                writer.write(frame)
            if server:
                server.publish(frame)
            if show:
                cv2.imshow("FPV detection", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if a.max_frames and n >= a.max_frames:
                break
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        reader.stop()
        for w in (writer, raw_writer):
            if w:
                w.release()
        if tracker:
            if a.events_mode == "tracks":
                for t in tracker.close_all():
                    log_track("leave", t)
            if tracker.totals:
                summary = ", ".join(f"{labels[c]} {k}" for c, k in
                                    sorted(tracker.totals.items(), key=lambda kv: -kv[1]))
                print(f"Unique objects: {summary}")
        if events:
            events.close()
        if server:
            server.stop()
        if show:
            cv2.destroyAllWindows()
    print(f"Done - {n} frames processed.")


if __name__ == "__main__":
    main()
