#!/usr/bin/env python3
"""Diagnose pole detection issues: confusion matrix + per-class recall."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path = [p for p in sys.path
            if Path(p).resolve().as_posix() != PROJECT_ROOT.as_posix()]

from ultralytics import YOLO

model = YOLO("v11_best.pt")
r = model.val(data="tongliao_all.yaml", imgsz=640, device=0, plots=True,
              save_conf=True, save_txt=True)

print("\n### Per-Class Breakdown ###")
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

print("\nDone. Copy the confusion_matrix.png to local and check which classes pole is confused with.")
