#!/usr/bin/env python3
"""Compare two YOLO models on tongliao_all val set."""

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path = [p for p in sys.path
            if Path(p).resolve().as_posix() != PROJECT_ROOT.as_posix()]

import torch
from ultralytics import YOLO


def compare(model_a_path, model_b_path, data_yaml):
    print(f"\n{'='*60}")
    print(f" Model Comparison")
    print(f"{'='*60}")
    print(f" Model A: {model_a_path}")
    print(f" Model B: {model_b_path}")
    print(f" Dataset: {data_yaml}")
    print(f"{'='*60}")

    # -- Model info --
    print("\n### Model Size ###")
    for label, path in [("A", model_a_path), ("B", model_b_path)]:
        size_mb = Path(path).stat().st_size / 1024**2
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model_obj = ckpt.get("model", None)
        if hasattr(model_obj, "parameters"):
            params_m = sum(p.numel() for p in model_obj.parameters())
        elif "ema" in ckpt:
            params_m = sum(p.numel() for p in ckpt["ema"].module.parameters())
        else:
            params_m = 0
        print(f"  Model {label}: {size_mb:.1f} MB, {params_m/1e6:.1f}M params")

    # -- Validation metrics --
    print("\n### Validation Metrics ###")
    results = {}
    for label, path in [("A", model_a_path), ("B", model_b_path)]:
        model = YOLO(path)
        r = model.val(data=data_yaml, imgsz=640, device=0, verbose=False, plots=False)
        results[label] = r
        print(f"  Model {label}:")
        print(f"    mAP@50:      {r.box.map50:.4f}")
        print(f"    mAP@50-95:   {r.box.map:.4f}")
        print(f"    Precision:   {r.box.mp:.4f}")
        print(f"    Recall:      {r.box.mr:.4f}")

    # -- Per-class breakdown --
    print("\n### Per-Class mAP@50 ###")
    names = results["A"].names
    for cls_id in sorted(names.keys()):
        name = names[cls_id]
        map_a = results["A"].box.ap50[cls_id] if cls_id < len(results["A"].box.ap50) else None
        map_b = results["B"].box.ap50[cls_id] if cls_id < len(results["B"].box.ap50) else None
        if map_a is not None and map_b is not None:
            diff = map_b - map_a
            sign = "+" if diff > 0 else ""
            print(f"  {name:15s}  A={map_a:.4f}  B={map_b:.4f}  ({sign}{diff:.4f})")
        elif map_a is not None:
            print(f"  {name:15s}  A={map_a:.4f}  B=N/A")
        elif map_b is not None:
            print(f"  {name:15s}  A=N/A  B={map_b:.4f}")

    # -- Speed benchmark --
    print("\n### Inference Speed (GPU 0, 640x640, pure forward pass) ###")
    for label, path in [("A", model_a_path), ("B", model_b_path)]:
        model = YOLO(path)
        dummy = torch.randn(1, 3, 640, 640).to("cuda:0")
        model.model.to("cuda:0").eval()
        for _ in range(50):
            model.model(dummy)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(200):
            model.model(dummy)
        torch.cuda.synchronize()
        pure_time = (time.time() - t0) / 200 * 1000
        fps = 1000 / pure_time
        print(f"  Model {label}: {pure_time:.1f} ms  |  ~{fps:.0f} FPS  (batch=1 forward)")

    # -- Summary --
    print(f"\n{'='*60}")
    a, b = results["A"], results["B"]
    winner_map = "B" if b.box.map > a.box.map else "A"
    winner_spd = "—"  # determined above
    print(f" mAP@50-95:  A={a.box.map:.4f}  vs  B={b.box.map:.4f}  →  {winner_map} wins")
    print(f" mAP@50:     A={a.box.map50:.4f}  vs  B={b.box.map50:.4f}")
    print(f" Precision:  A={a.box.mp:.4f}  vs  B={b.box.mp:.4f}")
    print(f" Recall:     A={a.box.mr:.4f}  vs  B={b.box.mr:.4f}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    script_dir = Path(__file__).resolve().parent
    data_yaml = script_dir / "tongliao_all.yaml"

    parser = argparse.ArgumentParser()
    parser.add_argument("--model-a", default="v8s_best_v4.pt", help="Path to model A")
    parser.add_argument("--model-b", default="v11_best.pt", help="Path to model B")
    parser.add_argument("--data", default=str(data_yaml))
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    compare(args.model_a, args.model_b, args.data)
