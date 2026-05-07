#!/usr/bin/env python3
"""
Data augmentation using SAM + copy-paste to balance tongliao_all dataset.

Strategy:
  - Use SAM to precisely segment rare-class objects from existing images.
  - Paste them onto diverse backgrounds with random transforms.
  - Auto-generate YOLO labels for each new image.

Output:  augmented images + labels in tongliao_all/train_aug/
"""

import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path = [p for p in sys.path
            if Path(p).resolve().as_posix() != PROJECT_ROOT.as_posix()]

from ultralytics import SAM
from tqdm import tqdm

# ── Config ──────────────────────────────────────────────────────
# Target: how many instances we want per class after augmentation
TARGET_INSTANCES = {
    0: 800,   # lost        (currently 160)
    1: 1000,  # move        (currently 466)
    3: 3000,  # pole        (currently 2108, need more diversity)
    4: 800,   # transformer (currently 163)
}
# ─────────────────────────────────────────────────────────────────


def load_labels(label_path, img_w, img_h):
    """Read YOLO label file, return [(cls_id, x1,y1,x2,y2), ...] in pixels."""
    boxes = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text().strip().splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(parts[0])
        cx, cy, w, h = map(float, parts[1:5])
        x1 = (cx - w / 2) * img_w
        y1 = (cy - h / 2) * img_h
        x2 = (cx + w / 2) * img_w
        y2 = (cy + h / 2) * img_h
        boxes.append((cls_id, x1, y1, x2, y2))
    return boxes


def extract_objects(data_dir, target_classes, use_sam=False, sam_model="mobile_sam.pt", device="cuda:0"):
    """
    Extract target-class objects from all training images.
    If use_sam=True, use SAM for precise mask; otherwise use bbox crop.
    Returns dict: {cls_id: [{image, mask, source_size}, ...]}
    """
    sam = None
    if use_sam:
        sam = SAM(sam_model)

    objects = {c: [] for c in target_classes}
    img_dir = data_dir / "train" / "images"
    label_dir = data_dir / "train" / "labels"
    img_paths = sorted(list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")))

    desc = "Extracting with SAM" if use_sam else "Extracting (bbox crop)"
    for img_path in tqdm(img_paths, desc=desc):
        label_path = label_dir / (img_path.stem + ".txt")
        if not label_path.exists():
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        boxes = load_labels(label_path, w, h)

        target_boxes = [(boxes[i][0], boxes[i][1:]) for i in range(len(boxes)) if boxes[i][0] in target_classes]

        for cls_id, (x1, y1, x2, y2) in target_boxes:
            if x2 - x1 < 10 or y2 - y1 < 10:
                continue

            pad_x = (x2 - x1) * 0.1
            pad_y = (y2 - y1) * 0.1
            bx1 = max(0, int(x1 - pad_x))
            by1 = max(0, int(y1 - pad_y))
            bx2 = min(w, int(x2 + pad_x))
            by2 = min(h, int(y2 + pad_y))

            obj_img = img[by1:by2, bx1:bx2].copy()
            obj_mask = np.ones((by2 - by1, bx2 - bx1), dtype=np.uint8) * 255

            if use_sam and sam is not None:
                try:
                    result = sam(img_path, bboxes=[[bx1, by1, bx2, by2]], device=device, verbose=False)
                    if result and result[0].masks is not None:
                        mask = result[0].masks.data[0].cpu().numpy().astype(np.uint8) * 255
                        obj_mask = mask[by1:by2, bx1:bx2]
                except Exception:
                    pass  # fallback to bbox crop

            objects[cls_id].append({
                "image": obj_img,
                "mask": obj_mask,
                "source_size": (bx2 - bx1, by2 - by1),
            })

    for c in target_classes:
        print(f"  Class {c}: extracted {len(objects[c])} objects")
    return objects


def collect_backgrounds(data_dir, num_bg=200):
    """
    Collect background candidates from training images.
    Prefer images that have fewer objects (simpler scenes).
    """
    img_dir = data_dir / "train" / "images"
    label_dir = data_dir / "train" / "labels"

    img_paths = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))
    scored = []
    for img_path in img_paths:
        label_path = label_dir / (img_path.stem + ".txt")
        n_objs = 0
        if label_path.exists():
            n_objs = len(label_path.read_text().strip().splitlines())
        scored.append((n_objs, img_path))

    # Take images with fewest objects, plus random sample
    scored.sort(key=lambda x: x[0])
    bg_paths = [p for _, p in scored[:num_bg // 2]]
    # Add some random ones for diversity
    rest = [p for _, p in scored[num_bg // 2:]]
    if rest:
        bg_paths += random.sample(rest, min(num_bg // 2, len(rest)))

    backgrounds = []
    for p in bg_paths:
        img = cv2.imread(str(p))
        if img is not None:
            backgrounds.append(img)
    print(f"  Collected {len(backgrounds)} background images")
    return backgrounds


def paste_object(bg, obj_img, obj_mask, x, y, scale, rotation, flip):
    """Paste a single object onto background with transforms. Returns updated bg and bbox."""
    h, w = obj_img.shape[:2]

    # Resize
    new_w = int(w * scale)
    new_h = int(h * scale)
    if new_w < 5 or new_h < 5:
        return bg, None

    obj = cv2.resize(obj_img, (new_w, new_h))
    mask = cv2.resize(obj_mask, (new_w, new_h))

    # Rotate
    if rotation != 0:
        M = cv2.getRotationMatrix2D((new_w // 2, new_h // 2), rotation, 1.0)
        obj = cv2.warpAffine(obj, M, (new_w, new_h), borderMode=cv2.BORDER_CONSTANT)
        mask = cv2.warpAffine(mask, M, (new_w, new_h), borderMode=cv2.BORDER_CONSTANT)

    # Flip
    if flip:
        obj = cv2.flip(obj, 1)
        mask = cv2.flip(mask, 1)

    # Place on background
    bg_h, bg_w = bg.shape[:2]
    paste_w = min(new_w, bg_w - x)
    paste_h = min(new_h, bg_h - y)
    if paste_w <= 0 or paste_h <= 0:
        return bg, None

    obj_crop = obj[:paste_h, :paste_w]
    mask_crop = mask[:paste_h, :paste_w]

    # Alpha blend edge (feather)
    mask_float = mask_crop.astype(np.float32) / 255.0
    mask_3ch = np.stack([mask_float] * 3, axis=-1)

    roi = bg[y:y + paste_h, x:x + paste_w]
    blended = (obj_crop * mask_3ch + roi * (1 - mask_3ch)).astype(np.uint8)
    bg[y:y + paste_h, x:x + paste_w] = blended

    # YOLO bbox: cx, cy, w, h normalized
    bx_cx = (x + paste_w / 2) / bg_w
    bx_cy = (y + paste_h / 2) / bg_h
    bx_w = paste_w / bg_w
    bx_h = paste_h / bg_h
    bbox = (bx_cx, bx_cy, bx_w, bx_h)

    return bg, bbox


def generate_augmented(objects, backgrounds, target_class, num_needed, output_dir):
    """Generate augmented images for a specific class."""
    if num_needed <= 0 or not objects.get(target_class):
        return 0

    img_dir = output_dir / "images"
    label_dir = output_dir / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    generated = 0
    obj_pool = objects[target_class]
    existing_count = sum(1 for _ in img_dir.glob("*.jpg"))

    pbar = tqdm(total=num_needed, desc=f"  Augmenting class {target_class}")
    while generated < num_needed:
        bg = random.choice(backgrounds).copy()
        bg_h, bg_w = bg.shape[:2]

        # Number of objects to paste in this image
        n_objects = random.randint(1, min(4, len(obj_pool)))
        labels = []
        occupied = []  # (x1,y1,x2,y2) to avoid overlap

        for _ in range(n_objects):
            obj_data = random.choice(obj_pool)
            obj_img = obj_data["image"]
            obj_mask = obj_data["mask"]

            scale = random.uniform(0.6, 1.4)
            rotation = random.uniform(-25, 25)
            flip = random.random() > 0.5

            # Random position, try to avoid overlap
            for _ in range(10):
                x = random.randint(0, max(1, bg_w - int(obj_img.shape[1] * scale)))
                y = random.randint(0, max(1, bg_h - int(obj_img.shape[0] * scale)))
                # Check overlap
                px1, py1 = x, y
                px2, py2 = x + int(obj_img.shape[1] * scale), y + int(obj_img.shape[0] * scale)
                overlap = False
                for ox1, oy1, ox2, oy2 in occupied:
                    iou = max(0, min(px2, ox2) - max(px1, ox1)) * max(0, min(py2, oy2) - max(py1, oy1))
                    if iou > (px2 - px1) * (py2 - py1) * 0.3:
                        overlap = True
                        break
                if not overlap:
                    break

            bg, bbox = paste_object(bg, obj_img, obj_mask, x, y, scale, rotation, flip)
            if bbox is not None:
                labels.append(f"{target_class} {bbox[0]:.6f} {bbox[1]:.6f} {bbox[2]:.6f} {bbox[3]:.6f}")
                occupied.append((px1, py1, px2, py2))

        # Save
        idx = existing_count + generated
        img_name = f"aug_cls{target_class}_{idx:06d}"
        cv2.imwrite(str(img_dir / f"{img_name}.jpg"), bg, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (label_dir / f"{img_name}.txt").write_text("\n".join(labels))
        generated += 1
        pbar.update(1)

    pbar.close()
    return generated


def count_instances(data_dir):
    """Count instances per class in training set."""
    label_dir = data_dir / "train" / "labels"
    counts = {}
    for lbl_path in label_dir.glob("*.txt"):
        for line in lbl_path.read_text().strip().splitlines():
            if line.strip():
                cls_id = int(line.split()[0])
                counts[cls_id] = counts.get(cls_id, 0) + 1
    return counts


def main():
    parser = argparse.ArgumentParser(description="Augment rare classes using SAM + copy-paste")
    parser.add_argument("--data", default="tongliao_all", help="Dataset directory")
    parser.add_argument("--sam-model", default="mobile_sam.pt",
                        choices=["mobile_sam.pt", "sam_b.pt", "sam_l.pt"])
    parser.add_argument("--device", default="0")
    parser.add_argument("--bg-count", type=int, default=200,
                        help="Number of background images to collect")
    parser.add_argument("--skip-sam", action="store_true",
                        help="Skip SAM extraction (use bbox crop only, faster but rougher)")
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    data_dir = script_dir / args.data
    output_dir = data_dir / "train_aug"
    device = f"cuda:{args.device}" if args.device not in ("cpu", "") else "cpu"

    print(f"Dataset: {data_dir}")
    print(f"Output:  {output_dir}")
    print(f"Device:  {device}")

    # 1. Count current instances
    print("\n[1/4] Counting current instances...")
    counts = count_instances(data_dir)
    for cls_id in sorted(counts.keys()):
        print(f"  Class {cls_id}: {counts[cls_id]}")

    # 2. Calculate how many to generate
    to_generate = {}
    for cls_id, target in TARGET_INSTANCES.items():
        current = counts.get(cls_id, 0)
        needed = target - current
        if needed > 0:
            to_generate[cls_id] = needed
            print(f"  Will generate {needed} for class {cls_id} ({current} -> {target})")

    if not to_generate:
        print("All classes already meet targets. Nothing to do.")
        return

    # 3. Extract objects (with or without SAM)
    use_sam = not args.skip_sam
    if use_sam:
        print(f"\n[2/4] Extracting objects with SAM ({args.sam_model})...")
    else:
        print("\n[2/4] Extracting objects (bbox crop only)...")
    objects = extract_objects(data_dir, list(to_generate.keys()),
                              use_sam=use_sam, sam_model=args.sam_model, device=device)

    # 4. Collect backgrounds
    print(f"\n[3/4] Collecting background images...")
    backgrounds = collect_backgrounds(data_dir, args.bg_count)
    if len(backgrounds) < 10:
        print("Too few backgrounds, using solid color fallbacks.")
        for _ in range(50):
            bg = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
            backgrounds.append(bg)

    # 5. Generate
    print(f"\n[4/4] Generating augmented images...")
    total = 0
    for cls_id, num in to_generate.items():
        n = generate_augmented(objects, backgrounds, cls_id, num, output_dir)
        total += n
        print(f"  Class {cls_id}: generated {n} images")

    print(f"\nDone. {total} augmented images saved to {output_dir}")
    print(f"Merge with original: copy {output_dir}/images/* and {output_dir}/labels/*")
    print(f"into tongliao_all/train/images/ and tongliao_all/train/labels/ respectively.")


if __name__ == "__main__":
    main()
