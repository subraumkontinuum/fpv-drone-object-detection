#!/usr/bin/env python3
"""Download a YOLO model fine-tuned on VisDrone (aerial footage) and export it to ONNX.

COCO models (yolo11n.onnx) are trained on everyday photos and miss most objects seen
from above. VisDrone models know the drone's view: pedestrian, people, bicycle, car,
van, truck, tricycle, awning-tricycle, bus, motor.

Usage:
    pip install ultralytics huggingface_hub
    python get_visdrone_model.py                                   # default model
    python get_visdrone_model.py --repo erbayat/yolov11n-visdrone  # smaller, faster, less accurate
    python get_visdrone_model.py --imgsz 960                       # better for small objects, slower

Writes visdrone.onnx; use it with:
    python fpv_detect.py --model visdrone
or load it in the browser app under "Model file".

Licences: the weights derive from Ultralytics YOLO (AGPL-3.0); the VisDrone dataset is
for academic use. Check both before any commercial use.
"""
import argparse
import os
import shutil
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="dronefreak/visdrone-yolov11m",
                    help="Hugging Face repo with VisDrone weights")
    ap.add_argument("--file", default="best.pt", help="weights file inside the repo")
    ap.add_argument("--imgsz", type=int, default=640, help="export input size (640 or 960)")
    ap.add_argument("--out", default="visdrone.onnx")
    a = ap.parse_args()

    try:
        from huggingface_hub import hf_hub_download
        from ultralytics import YOLO
    except ImportError:
        sys.exit("Needs: pip install ultralytics huggingface_hub")

    print(f"Downloading {a.repo}/{a.file} ...")
    try:
        pt = hf_hub_download(repo_id=a.repo, filename=a.file)
    except Exception as e:
        sys.exit(f"Download failed: {e}\nCheck the repo name on huggingface.co (search 'visdrone yolo11').")

    print("Exporting to ONNX ...")
    model = YOLO(pt)
    print("Classes:", ", ".join(model.names.values()))
    onnx_path = model.export(format="onnx", imgsz=a.imgsz, simplify=True, dynamic=False)
    shutil.move(onnx_path, a.out)
    print(f"Done: {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
