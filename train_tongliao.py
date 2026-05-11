#!/usr/bin/env python3
"""Train YOLO11 on tongliao_all dataset."""

import sys
from pathlib import Path

# Use pip-installed ultralytics, not local source
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path = [p for p in sys.path
            if Path(p).resolve().as_posix() != PROJECT_ROOT.as_posix()]

from ultralytics import YOLO


def main():
    import ultralytics
    print(f"ultralytics {ultralytics.__version__}  |  {ultralytics.__file__}")

    script_dir = Path(__file__).resolve().parent
    data_yaml = script_dir / "tongliao_all.yaml"

    if not data_yaml.exists():
        print(f"ERROR: {data_yaml} not found.")
        sys.exit(1)

    if not (script_dir / "tongliao_all").exists():
        print(f"WARNING: tongliao_all/ not found. Upload the dataset first.")

    import argparse
    parser = argparse.ArgumentParser(description="Train YOLO11 on tongliao_all")
    parser.add_argument("--model", default="yolo11s.pt", help="Model .pt or .yaml path")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr0", type=float, default=0.01)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--project", default="runs/train")
    parser.add_argument("--name", default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    model = YOLO(args.model)

    print(f"\nStarting training: model={args.model} epochs={args.epochs} batch={args.batch} device={args.device} workers={args.workers}\n")

    results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        workers=args.workers,
        lr0=args.lr0,
        patience=args.patience,
        project=args.project,
        name=args.name,
        resume=args.resume,
        mosaic=1.0,
        mixup=0.1,
        degrees=10.0,
        scale=0.5,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        shear=5.0,
        perspective=0.0005,
        erasing=0.1,
        close_mosaic=10,
        optimizer="auto",
        warmup_epochs=3.0,
        plots=True,
        save=True,
        val=True,
    )

    print(f"\nDone. Best model: {results.save_dir / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
