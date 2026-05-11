#!/usr/bin/env python3
"""
Data augmentation: paste rare-class objects onto visually-similar backgrounds.

Core idea:
  - Extract objects (bbox crop) from training images, record their surrounding color.
  - Collect background images, compute their average color.
  - When pasting, pick backgrounds whose color is closest to the object's original context.
  - Simple feathered alpha blend — no color distortion, no Poisson.
"""

import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path = [p for p in sys.path
            if Path(p).resolve().as_posix() != PROJECT_ROOT.as_posix()]

from tqdm import tqdm

# Target instances per class after augmentation
TARGET_INSTANCES = {
    0: 800,
    1: 1000,
    3: 3000,
    4: 800,
}


# ── Helpers ─────────────────────────────────────────────────────
def load_labels(label_path, img_w, img_h):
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


def feather_mask(h, w):
    """Elliptical mask with light Gaussian blur on edges only."""
    yy, xx = np.ogrid[:h, :w]
    cx, cy = w / 2, h / 2
    rx, ry = w * 0.44, h * 0.44
    d = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
    mask = np.clip(1.0 - np.clip(d - 1.0, 0, None) / 0.2, 0, 1)
    mask = (mask * 255).astype(np.uint8)
    k = max(3, min(w, h) // 20 * 2 + 1)
    return cv2.GaussianBlur(mask, (k, k), 0)


def count_instances(data_dir):
    counts = {}
    label_dir = data_dir / "train" / "labels"
    for lbl_path in label_dir.glob("*.txt"):
        for line in lbl_path.read_text().strip().splitlines():
            if line.strip():
                cls_id = int(line.split()[0])
                counts[cls_id] = counts.get(cls_id, 0) + 1
    return counts


# ── Extract objects ─────────────────────────────────────────────
def extract_objects(data_dir, target_classes):
    """Extract bbox crops + record the surrounding context color."""
    objects = {c: [] for c in target_classes}
    img_dir = data_dir / "train" / "images"
    label_dir = data_dir / "train" / "labels"
    img_paths = sorted(list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")))

    for img_path in tqdm(img_paths, desc="Extracting objects"):
        label_path = label_dir / (img_path.stem + ".txt")
        if not label_path.exists():
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        boxes = load_labels(label_path, w, h)

        for cls_id, x1, y1, x2, y2 in boxes:
            if cls_id not in target_classes:
                continue
            if x2 - x1 < 10 or y2 - y1 < 10:
                continue

            # Pad bbox slightly
            pad_x = (x2 - x1) * 0.15
            pad_y = (y2 - y1) * 0.15
            bx1 = max(0, int(x1 - pad_x))
            by1 = max(0, int(y1 - pad_y))
            bx2 = min(w, int(x2 + pad_x))
            by2 = min(h, int(y2 + pad_y))

            obj_img = img[by1:by2, bx1:bx2].copy()

            # Context color = area just outside the bbox (for background matching)
            # Expand further outward, take the ring
            ctx_x1 = max(0, int(bx1 - (bx2 - bx1) * 0.3))
            ctx_y1 = max(0, int(by1 - (by2 - by1) * 0.3))
            ctx_x2 = min(w, int(bx2 + (bx2 - bx1) * 0.3))
            ctx_y2 = min(h, int(by2 + (by2 - by1) * 0.3))
            context_region = img[ctx_y1:ctx_y2, ctx_x1:ctx_x2]
            context_color = context_region.mean(axis=(0, 1))

            objects[cls_id].append({
                "image": obj_img,
                "context_color": context_color,
                "src_size": (bx2 - bx1, by2 - by1),
            })

    for c in target_classes:
        print(f"  Class {c}: extracted {len(objects[c])} objects")
    return objects


# ── Collect backgrounds ─────────────────────────────────────────
def collect_backgrounds(data_dir, num_bg=200):
    """Collect backgrounds with their average color for matching."""
    img_dir = data_dir / "train" / "images"
    label_dir = data_dir / "train" / "labels"

    img_paths = sorted(list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")))
    scored = []
    for img_path in img_paths:
        label_path = label_dir / (img_path.stem + ".txt")
        n_objs = 0
        if label_path.exists():
            n_objs = len(label_path.read_text().strip().splitlines())
        scored.append((n_objs, img_path))

    scored.sort(key=lambda x: x[0])
    selected = [p for _, p in scored[:num_bg // 2]]
    rest = [p for _, p in scored[num_bg // 2:]]
    if rest:
        selected += random.sample(rest, min(num_bg // 2, len(rest)))

    backgrounds = []
    for p in selected:
        img = cv2.imread(str(p))
        if img is not None:
            backgrounds.append({
                "image": img,
                "avg_color": img.mean(axis=(0, 1)),
            })
    print(f"  Collected {len(backgrounds)} backgrounds")
    return backgrounds


# ── Synthetic backgrounds ───────────────────────────────────────
def add_synthetic_backgrounds(backgrounds, num_each=50):
    """Add diverse synthetic backgrounds to improve env generalization."""
    h, w = 640, 640

    # 1. Solid color + slight noise
    for _ in range(num_each):
        c = np.random.randint(30, 225, (3,), dtype=np.uint8)
        img = np.full((h, w, 3), c.tolist(), dtype=np.uint8)
        noise = np.random.randint(-8, 9, (h, w, 3), dtype=np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        backgrounds.append({"image": img, "avg_color": img.mean(axis=(0, 1))})

    # 2. Gradient (horizontal / vertical / diagonal)
    for _ in range(num_each):
        c1 = np.random.randint(30, 225, (3,), dtype=np.uint8).astype(np.float32)
        c2 = np.random.randint(30, 225, (3,), dtype=np.uint8).astype(np.float32)
        direction = random.choice(["h", "v", "diag"])
        if direction == "h":
            t = np.linspace(0, 1, w, dtype=np.float32).reshape(1, w, 1)
        elif direction == "v":
            t = np.linspace(0, 1, h, dtype=np.float32).reshape(h, 1, 1)
        else:
            t = (np.linspace(0, 1, h, dtype=np.float32).reshape(h, 1, 1) +
                 np.linspace(0, 1, w, dtype=np.float32).reshape(1, w, 1)) / 2
        img = (c1 * (1 - t) + c2 * t).astype(np.uint8)
        backgrounds.append({"image": img, "avg_color": img.mean(axis=(0, 1))})

    # 3. Gaussian noise texture (simulates grass/gravel etc.)
    for _ in range(num_each):
        base = np.random.randint(30, 180, (3,), dtype=np.uint8).astype(np.float32)
        noise = np.random.randn(h, w, 3).astype(np.float32) * 30
        img = np.clip(base.reshape(1, 1, 3) + noise, 0, 255).astype(np.uint8)
        img = cv2.GaussianBlur(img, (5, 5), 0)
        backgrounds.append({"image": img, "avg_color": img.mean(axis=(0, 1))})

    # 4. Grid / stripe patterns
    for _ in range(num_each):
        c1 = np.random.randint(30, 200, (3,), dtype=np.uint8)
        c2 = np.random.randint(30, 200, (3,), dtype=np.uint8)
        gs = random.randint(20, 80)
        ptype = random.choice(["grid", "stripe_h", "stripe_v"])
        img = np.zeros((h, w, 3), dtype=np.uint8)
        if ptype == "grid":
            for i in range(0, h, gs):
                for j in range(0, w, gs):
                    img[i:i + gs // 2, j:j + gs // 2] = c1.tolist()
            img[img.sum(axis=2) == 0] = c2.tolist()
        elif ptype == "stripe_h":
            for i in range(0, h, gs):
                color = c1.tolist() if (i // gs) % 2 == 0 else c2.tolist()
                img[i:i + gs // 2, :] = color
        else:
            for j in range(0, w, gs):
                color = c1.tolist() if (j // gs) % 2 == 0 else c2.tolist()
                img[:, j:j + gs // 2] = color
        backgrounds.append({"image": img, "avg_color": img.mean(axis=(0, 1))})

    print(f"  Added {num_each * 4} synthetic backgrounds")
    return backgrounds


# ── Paste ───────────────────────────────────────────────────────
def paste_object(bg, obj_img, x, y, scale, rotation, flip, allow_partial=False):
    """Paste with light feathered edge, no color change. Returns (bg, bbox_or_None).

    allow_partial: if True, object can be partially outside the frame.
                   The visible portion is pasted and the bbox reflects it.
    """
    h, w = obj_img.shape[:2]
    new_w = int(w * scale)
    new_h = int(h * scale)
    if new_w < 10 or new_h < 10:
        return bg, None
    bg_h, bg_w = bg.shape[:2]

    # Source crop offsets (for partial visibility)
    src_x1 = 0
    src_y1 = 0
    dst_x = x
    dst_y = y

    if allow_partial:
        if x < 0:
            src_x1 = -x
            dst_x = 0
        if y < 0:
            src_y1 = -y
            dst_y = 0

    paste_w = min(new_w - src_x1, bg_w - dst_x)
    paste_h = min(new_h - src_y1, bg_h - dst_y)
    if paste_w <= 0 or paste_h <= 0:
        return bg, None

    obj = cv2.resize(obj_img, (new_w, new_h))
    mask = feather_mask(new_h, new_w)

    if rotation != 0:
        M = cv2.getRotationMatrix2D((new_w // 2, new_h // 2), rotation, 1.0)
        obj = cv2.warpAffine(obj, M, (new_w, new_h), borderMode=cv2.BORDER_REPLICATE)
        mask = cv2.warpAffine(mask, M, (new_w, new_h), borderMode=cv2.BORDER_CONSTANT)

    if flip:
        obj = cv2.flip(obj, 1)
        mask = cv2.flip(mask, 1)

    obj_crop = obj[src_y1:src_y1 + paste_h, src_x1:src_x1 + paste_w]
    mask_crop = mask[src_y1:src_y1 + paste_h, src_x1:src_x1 + paste_w].astype(np.float32) / 255.0
    mask_3ch = mask_crop[:, :, np.newaxis]

    roi = bg[dst_y:dst_y + paste_h, dst_x:dst_x + paste_w].astype(np.float32)
    obj_f = obj_crop.astype(np.float32)
    blended = (obj_f * mask_3ch + roi * (1 - mask_3ch)).astype(np.uint8)
    bg[dst_y:dst_y + paste_h, dst_x:dst_x + paste_w] = blended

    bx_cx = (dst_x + paste_w / 2) / bg_w
    bx_cy = (dst_y + paste_h / 2) / bg_h
    bx_w = paste_w / bg_w
    bx_h = paste_h / bg_h
    return bg, (bx_cx, bx_cy, bx_w, bx_h)


# ── Generate ────────────────────────────────────────────────────
def generate_augmented(objects, backgrounds, target_class, num_needed, output_dir):
    if num_needed <= 0 or not objects.get(target_class):
        return 0

    img_dir = output_dir / "images"
    label_dir = output_dir / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    generated = 0
    obj_pool = objects[target_class]
    existing_count = sum(1 for _ in img_dir.glob("*.jpg"))

    pbar = tqdm(total=num_needed, desc=f"  Class {target_class}")
    while generated < num_needed:
        # Pick an object, then find a well-matched background
        obj_data = random.choice(obj_pool)
        obj_color = obj_data["context_color"]

        # Find top-K closest backgrounds
        scored = sorted(backgrounds,
                        key=lambda bg: np.linalg.norm(bg["avg_color"] - obj_color))
        bg_candidates = scored[:max(3, len(scored) // 10)]
        bg = random.choice(bg_candidates)["image"].copy()
        bg_h, bg_w = bg.shape[:2]

        n_objects = random.randint(1, min(3, len(obj_pool)))
        labels = []
        occupied = []

        for _ in range(n_objects):
            obj_d = random.choice(obj_pool)
            o_img = obj_d["image"]
            o_color = obj_d["context_color"]
            # Match bg to this specific object too
            c_scored = sorted(backgrounds,
                              key=lambda b: np.linalg.norm(b["avg_color"] - o_color))

            scale = random.uniform(0.75, 1.15)
            rotation = random.uniform(-12, 12)
            flip = random.random() > 0.5

            ow, oh = int(o_img.shape[1] * scale), int(o_img.shape[0] * scale)
            for _ in range(15):
                x = random.randint(0, max(1, bg_w - ow))
                y = random.randint(0, max(1, bg_h - oh))
                px2, py2 = x + ow, y + oh
                overlap = any(
                    max(0, min(px2, ox2) - max(x, ox1)) *
                    max(0, min(py2, oy2) - max(y, oy1))
                    > (px2 - x) * (py2 - y) * 0.3
                    for ox1, oy1, ox2, oy2 in occupied
                )
                if not overlap:
                    break

            bg, bbox = paste_object(bg, o_img, x, y, scale, rotation, flip)
            if bbox is not None:
                labels.append(f"{target_class} {bbox[0]:.6f} {bbox[1]:.6f} {bbox[2]:.6f} {bbox[3]:.6f}")
                occupied.append((x, y, px2, py2))

        idx = existing_count + generated
        img_name = f"aug_cls{target_class}_{idx:06d}"
        cv2.imwrite(str(img_dir / f"{img_name}.jpg"), bg, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (label_dir / f"{img_name}.txt").write_text("\n".join(labels))
        generated += 1
        pbar.update(1)

    pbar.close()
    print(f"  Class {target_class}: generated {generated} images")
    return generated


# ── Generate close-up ────────────────────────────────────────────
def generate_closeup(objects, backgrounds, target_classes, num_per_class, output_dir):
    """Generate close-up images: objects scaled 2-4x, possibly off-frame.
    Simulates low-altitude drone footage where the crate fills most of the view.
    """
    img_dir = output_dir / "images"
    label_dir = output_dir / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    generated = 0
    existing_count = sum(1 for _ in img_dir.glob("*.jpg"))
    class_counts = {c: 0 for c in target_classes}

    # Flatten object pool with class labels
    obj_pool = {c: objects.get(c, []) for c in target_classes}

    total = num_per_class * len(target_classes)
    pbar = tqdm(total=total, desc="  Close-up")

    while any(class_counts[c] < num_per_class for c in target_classes):
        # Pick a class that still needs images
        available = [c for c in target_classes if class_counts[c] < num_per_class]
        target_class = random.choice(available)

        obj_list = obj_pool[target_class]
        if not obj_list:
            print(f"  WARNING: no objects for class {target_class}, skipping")
            class_counts[target_class] = num_per_class  # mark done
            continue

        obj_data = random.choice(obj_list)
        obj_color = obj_data["context_color"]

        scored = sorted(backgrounds,
                        key=lambda bg: np.linalg.norm(bg["avg_color"] - obj_color))
        bg_candidates = scored[:max(3, len(scored) // 10)]
        bg = random.choice(bg_candidates)["image"].copy()
        bg_h, bg_w = bg.shape[:2]

        o_img = obj_data["image"]
        scale = random.uniform(2.0, 4.0)
        rotation = random.uniform(-8, 8)
        flip = random.random() > 0.5

        ow, oh = int(o_img.shape[1] * scale), int(o_img.shape[0] * scale)

        # Allow x,y to go negative or exceed bg limits — object partially off-frame
        x_min = -ow + max(ow // 3, 40)
        x_max = bg_w - max(ow // 3, 40)
        y_min = -oh + max(oh // 3, 40)
        y_max = bg_h - max(oh // 3, 40)
        if x_max <= x_min:
            x_min, x_max = -ow // 2, bg_w - ow // 4
        if y_max <= y_min:
            y_min, y_max = -oh // 2, bg_h - oh // 4

        x = random.randint(x_min, x_max)
        y = random.randint(y_min, y_max)

        bg, bbox = paste_object(bg, o_img, x, y, scale, rotation, flip, allow_partial=True)
        if bbox is None:
            continue

        labels = [f"{target_class} {bbox[0]:.6f} {bbox[1]:.6f} {bbox[2]:.6f} {bbox[3]:.6f}"]

        idx = existing_count + generated + 1
        img_name = f"closeup_cls{target_class}_{idx:06d}"
        cv2.imwrite(str(img_dir / f"{img_name}.jpg"), bg, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (label_dir / f"{img_name}.txt").write_text("\n".join(labels))
        generated += 1
        class_counts[target_class] += 1
        pbar.update(1)

    pbar.close()
    for c in target_classes:
        print(f"  Class {c} close-up: generated {class_counts[c]} images")
    return generated

# ── Main ────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Augment rare classes via copy-paste")
    parser.add_argument("--data", default="tongliao_all")
    parser.add_argument("--device", default="0")
    parser.add_argument("--bg-count", type=int, default=300)
    parser.add_argument("--close-up", type=int, default=0,
                        help="Generate N close-up images per class (imitates low-altitude shots)")
    parser.add_argument("--close-up-classes", default="1,2",
                        help="Comma-separated class IDs for close-up mode (default: 1,2)")
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    data_dir = script_dir / args.data
    output_dir = data_dir / "train_aug"

    print(f"Dataset: {data_dir}")
    print(f"Output:  {output_dir}")

    # 1. Count
    print("\n[1/4] Counting instances...")
    counts = count_instances(data_dir)
    for cid in sorted(counts):
        print(f"  Class {cid}: {counts[cid]}")

    # 2. Collect backgrounds
    print(f"\n[2/4] Collecting backgrounds...")
    backgrounds = collect_backgrounds(data_dir, args.bg_count)
    backgrounds = add_synthetic_backgrounds(backgrounds, num_each=50)

    if args.close_up > 0:
        close_up_classes = [int(c.strip()) for c in args.close_up_classes.split(",")]
        print(f"\n[3/4] Extracting objects for close-up classes: {close_up_classes}")
        close_up_objects = extract_objects(data_dir, close_up_classes)

        print(f"\n[4/4] Generating close-up: {args.close_up} per class")
        generate_closeup(close_up_objects, backgrounds, close_up_classes,
                         args.close_up, output_dir)
    else:
        # 3. Plan
        to_generate = {}
        for cid, target in TARGET_INSTANCES.items():
            current = counts.get(cid, 0)
            need = target - current
            if need > 0:
                to_generate[cid] = need
                print(f"  → class {cid}: {current} → {target} (generate {need})")

        if not to_generate:
            print("Nothing to do.")
            return

        # 4. Extract
        print("\n[3/4] Extracting objects (bbox crop)...")
        objects = extract_objects(data_dir, list(to_generate.keys()))

        # 5. Generate
        print(f"\n[4/4] Generating...")
        for cid, num in to_generate.items():
            generate_augmented(objects, backgrounds, cid, num, output_dir)

    print(f"\nDone → {output_dir}")


if __name__ == "__main__":
    main()
