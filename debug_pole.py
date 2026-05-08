#!/usr/bin/env python3
"""Diagnose detection issues: confusion matrix + per-class Precision/Recall/F1."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path = [p for p in sys.path
            if Path(p).resolve().as_posix() != PROJECT_ROOT.as_posix()]

from ultralytics import YOLO

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="v11s_best.pt")
parser.add_argument("--data", default="tongliao_all.yaml")
parser.add_argument("--device", default="0")
args = parser.parse_args()

model = YOLO(args.model)
r = model.val(data=args.data, imgsz=640, device=args.device, plots=True,
              save_conf=True, save_txt=True)

print(f"\n### Per-Class Breakdown ({args.model}) ###")
for cid, name in r.names.items():
    p = r.box.p[cid] if cid < len(r.box.p) else -1
    rec = r.box.r[cid] if cid < len(r.box.r) else -1
    ap50 = r.box.ap50[cid] if cid < len(r.box.ap50) else -1
    f1 = r.box.f1[cid] if cid < len(r.box.f1) else -1
    print(f"  {name:15s}  P={p:.4f}  R={rec:.4f}  F1={f1:.4f}  mAP50={ap50:.4f}")

print("\n### Confusion Matrix ###")
cm_paths = list(Path.cwd().glob("runs/val/**/confusion_matrix.png"))
for p in cm_paths:
    print(f"  {p}")

print("\nDone.")
