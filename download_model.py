#!/usr/bin/env python3
"""Download the YOLO11n ONNX model (~11 MB) from the official ultralytics/assets release."""
import os
import sys
import urllib.request

YOLO_URL = ("https://github.com/ultralytics/assets/releases/"
            "download/v8.3.0/yolo11n.onnx")


def fetch(url, dest):
    if os.path.exists(dest):
        print(f"already there: {dest}")
        return
    print(f"downloading {url}")
    tmp = dest + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while True:
            chunk = r.read(1 << 16)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:.1f}/{total / 1e6:.1f} MB", end="", flush=True)
    print()
    os.replace(tmp, dest)


def main():
    fetch(YOLO_URL, "yolo11n.onnx")
    print("Model ready.")


if __name__ == "__main__":
    main()
