#!/usr/bin/env python3
"""
Qwen 两阶段目标检测：定位 → 裁剪放大 → 分类
1. 阶段一：全图找所有底座位置（粗框）
2. 阶段二：以候选框 3 倍范围裁剪，分类 lost/move/normal
   裁剪图保存到 out_dir/crops/
"""

import base64
import sys
from pathlib import Path

import cv2
from openai import OpenAI

QWEN_URL = "http://localhost:8000/v1"
QWEN_MODEL = "qwen3.6-27b"

# Default few-shot example images (relative to project root)
_EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"

CLASS_NAMES = {0: "lost", 1: "move", 2: "normal"}
CLASS_IDS = {v: k for k, v in CLASS_NAMES.items()}

LOCALIZE_PROMPT = """你是电力巡检检测器。找出图中所有的水泥底座（不管上面有没有箱子）。

水泥底座特征：平坦的白色/灰色矩形台子，通常比上面的箱子大一圈。即使是空底座也要找出来。

对每个底座输出一行，用占位class=0:
0 <x中心> <y中心> <宽度> <高度>

坐标归一化到0-1（像素坐标除以图片宽高）。
框要包含底座+上面的箱子（整体）。
只输出坐标行。无目标输出 NONE"""

CLASSIFY_PROMPT = """你是电力巡检检测器。图中是水泥底座区域的放大图。判断底座状态，只输出一个词。

=== 三类状态定义 ===
lost: 底座上没有箱子。能看到裸露的底座顶面。
normal: 底座上有箱子，箱子端正对齐，处于正常的安装位置。
move: 底座上有箱子，但箱子位置发生了变化。只要和正常位置有一点点偏差就是 move，包括旋转、平移、倾斜、翘起等。

=== 判断方法 ===
1. 确认底座上有没有箱子 → 没有就是 lost
2. 有箱子 → 查看是否有任何位置偏移 → 有一点偏移就是 move
3. 完全端正无偏移 → normal

注意：宁可错判为 move，不可漏判。有任何疑问就输出 move。

只输出一个词: lost / move / normal"""


def _encode_image(image_bgr):
    """Encode BGR image to base64 JPEG string."""
    h, w = image_bgr.shape[:2]
    if max(h, w) > 600:
        scale = 600 / max(h, w)
        image_bgr = cv2.resize(image_bgr, (int(w * scale), int(h * scale)))
    _, jpg = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(jpg).decode()


def qwen_chat(image_bgr, system_prompt, user_text, qwen_url, max_tokens=512, temperature=0.1):
    """Send image to Qwen, return text response."""
    h, w = image_bgr.shape[:2]

    # Resize large images to save tokens
    if max(h, w) > 800:
        scale = 800 / max(h, w)
        image_bgr = cv2.resize(image_bgr, (int(w * scale), int(h * scale)))
        h, w = image_bgr.shape[:2]

    _, jpg = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    img_b64 = base64.b64encode(jpg).decode()

    client = OpenAI(base_url=qwen_url, api_key="EMPTY")
    resp = client.chat.completions.create(
        model=QWEN_MODEL,
        messages=[{
            "role": "system",
            "content": system_prompt,
        }, {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                {"type": "text", "text": user_text},
            ],
        }],
        max_tokens=max_tokens,
        temperature=temperature,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    msg = resp.choices[0].message
    reasoning = getattr(msg, "reasoning", "") or getattr(msg, "reasoning_content", "") or ""
    if reasoning:
        print(f"  [reasoning: {len(reasoning)} chars]")
    return (msg.content or "").strip(), (h, w)


def localize_objects(image_bgr, qwen_url=QWEN_URL, max_tokens=2048):
    """Stage 1: Find all bases in full image, return list of normalized bboxes."""
    h, w = image_bgr.shape[:2]
    content, (resized_h, resized_w) = qwen_chat(
        image_bgr, LOCALIZE_PROMPT,
        f"Detect all concrete bases. Output normalized YOLO format. Image is {w}x{h}px.",
        qwen_url, max_tokens,
    )
    bboxes = _parse_bboxes(content, resized_w, resized_h)
    return bboxes


def _parse_bboxes(text, img_w, img_h):
    """Parse YOLO-format lines into list of normalized (cx, cy, w, h). Class is ignored."""
    bboxes = []
    if not text:
        return bboxes
    for line in text.strip().split("\n"):
        line = line.strip()
        if not line or line.upper() == "NONE":
            continue
        if "no obj" in line.lower():
            continue
        parts = line.split()
        if len(parts) >= 5:
            try:
                cx, cy, bw, bh = map(float, parts[1:5])
                if cx > 1.5 or cy > 1.5:
                    cx, cy = cx / img_w, cy / img_h
                    bw, bh = bw / img_w, bh / img_h
                cx, cy = max(0.0, min(1.0, cx)), max(0.0, min(1.0, cy))
                bw, bh = max(0.01, min(1.0, bw)), max(0.01, min(1.0, bh))
                bboxes.append((cx, cy, bw, bh))
            except (ValueError, IndexError):
                continue
    return bboxes


def crop_region(image_bgr, cx, cy, bw, bh):
    """Crop with 3x expansion around the bbox, resize so max dim = 600."""
    h, w = image_bgr.shape[:2]

    x1 = int((cx - bw * 2.5) * w)
    y1 = int((cy - bh * 2.5) * h)
    x2 = int((cx + bw * 2.5) * w)
    y2 = int((cy + bh * 2.5) * h)

    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)

    crop = image_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return None

    ch, cw = crop.shape[:2]
    if max(ch, cw) > 600:
        scale = 600 / max(ch, cw)
        crop = cv2.resize(crop, (int(cw * scale), int(ch * scale)))

    return crop


def classify_crop(crop_bgr, examples, qwen_url=QWEN_URL):
    """Stage 2: Classify a cropped region as lost/move/normal, with few-shot examples."""
    # Build messages: system + example images + query
    messages = [{"role": "system", "content": CLASSIFY_PROMPT}]

    example_labels = [
        ("normal", "这是 normal — 箱子端正，与底座对齐，处于正常安装位置"),
        ("move", "这是 move — 箱子位置发生了偏移（旋转/平移/倾斜等）"),
        ("lost", "这是 lost — 底座上没有箱子，能看到裸露的底座顶面"),
    ]
    for name, label_text in example_labels:
        if examples.get(name) is not None:
            img_b64 = _encode_image(examples[name])
            messages.append({
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                    {"type": "text", "text": label_text},
                ],
            })

    # Add query image
    query_b64 = _encode_image(crop_bgr)
    messages.append({
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{query_b64}"}},
            {"type": "text", "text": "分类这张图。只输出一个词: lost / move / normal"},
        ],
    })

    client = OpenAI(base_url=qwen_url, api_key="EMPTY")
    resp = client.chat.completions.create(
        model=QWEN_MODEL,
        messages=messages,
        max_tokens=32,
        temperature=0.1,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    content = (resp.choices[0].message.content or "").strip()
    content_lower = content.lower().strip()
    for name, cls_id in CLASS_IDS.items():
        if name in content_lower:
            return cls_id
    # If model output doesn't match, try harder
    if "空" in content or "裸露" in content or "没有" in content:
        return 0  # lost
    if "偏" in content or "移" in content or "倾斜" in content or "歪" in content or "不平行" in content:
        return 1  # move
    if "正常" in content or "端正" in content or "居中" in content or "平行" in content:
        return 2  # normal
    print(f"  WARNING: unparseable classification: '{content}'")
    return 2  # default to normal


def draw_on_image(image_bgr, dets):
    """Draw bounding boxes on image from parsed detections."""
    h, w = image_bgr.shape[:2]
    colors = {0: (0, 0, 255), 1: (0, 255, 0), 2: (255, 0, 0)}

    for cls_id, cx, cy, bw, bh in dets:
        x1 = int((cx - bw / 2) * w)
        y1 = int((cy - bh / 2) * h)
        x2 = int((cx + bw / 2) * w)
        y2 = int((cy + bh / 2) * h)
        name = CLASS_NAMES.get(cls_id, str(cls_id))
        color = colors.get(cls_id, (128, 128, 128))
        cv2.rectangle(image_bgr, (x1, y1), (x2, y2), color, 2)
        label = f"{name}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(image_bgr, (x1, y1 - th - 4), (x1 + tw, y1), color, -1)
        cv2.putText(image_bgr, label, (x1, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    return image_bgr


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Qwen two-stage detection: localize → crop → classify")
    parser.add_argument("--image", required=True, help="Input image path")
    parser.add_argument("--qwen", default=QWEN_URL, help="Qwen API URL")
    parser.add_argument("--out-dir", default="qwen_output", help="Output directory")
    parser.add_argument("--max-tokens", type=int, default=2048, help="Max tokens for stage 1")
    parser.add_argument("--example-normal", default=None, help="Few-shot example image for 'normal' class")
    parser.add_argument("--example-move", default=None, help="Few-shot example image for 'move' class")
    parser.add_argument("--example-lost", default=None, help="Few-shot example image for 'lost' class")
    args = parser.parse_args()

    # Load few-shot examples (CLI arg overrides default in <project>/examples/)
    examples = {}
    for name, cli_path in [("normal", args.example_normal), ("move", args.example_move), ("lost", args.example_lost)]:
        path = cli_path or (_EXAMPLES_DIR / f"{name}.jpg")
        if path:
            img = cv2.imread(str(path))
            if img is None:
                if cli_path:
                    print(f"WARNING: Cannot read example image: {path}")
            else:
                examples[name] = img
                print(f"Example [{name}]: {path}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.image).stem

    print(f"\nLoading: {args.image}")
    frame = cv2.imread(args.image)
    if frame is None:
        print(f"ERROR: Cannot read {args.image}")
        sys.exit(1)

    orig_h, orig_w = frame.shape[:2]
    print(f"Image: {orig_w}x{orig_h}")

    # === Stage 1: Localize ===
    print(f"\n[Stage 1] Localizing bases with {QWEN_MODEL} ...")
    bboxes = localize_objects(frame, args.qwen, args.max_tokens)

    print(f"  Found {len(bboxes)} base(s)")
    if not bboxes:
        print("No bases detected, exiting.")
        return

    # === Stage 2: Classify each crop ===
    crops_dir = out_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n[Stage 2] Classifying each crop (3x expansion) ...")
    dets = []
    for i, (cx, cy, bw, bh) in enumerate(bboxes):
        crop = crop_region(frame, cx, cy, bw, bh)
        if crop is None:
            print(f"  [{i+1}/{len(bboxes)}] crop failed, skipping")
            continue

        # Save crop immediately (before classification, in case API fails)
        crop_path = crops_dir / f"{i+1:02d}.jpg"
        ok = cv2.imwrite(str(crop_path), crop)
        print(f"  [{i+1}/{len(bboxes)}] crop {crop.shape[1]}x{crop.shape[0]} saved={ok} → {crop_path}", flush=True)
        print(f"         classifying → ", end="", flush=True)
        try:
            cls_id = classify_crop(crop, examples, args.qwen)
        except Exception as e:
            print(f"ERROR: {e}")
            continue
        name = CLASS_NAMES[cls_id]
        print(f"{name}")
        dets.append((cls_id, cx, cy, bw, bh))

    # === Results ===
    print(f"\n{'='*50}")
    print(f"Results: {len(dets)} objects")
    cls_counts = {}
    for cls_id, cx, cy, bw, bh in dets:
        name = CLASS_NAMES[cls_id]
        cls_counts[name] = cls_counts.get(name, 0) + 1
        print(f"  {name:8s}  cx={cx:.4f}  cy={cy:.4f}  w={bw:.4f}  h={bh:.4f}")
    print(f"Summary: " + ", ".join(f"{k}={v}" for k, v in cls_counts.items()))

    # Save labels
    labels_path = out_dir / f"{stem}.txt"
    lines = [f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for c, x, y, w, h in dets]
    with open(labels_path, "w") as f:
        f.write("\n".join(lines))
    print(f"\nLabels saved: {labels_path}")

    # Save annotated image
    draw_path = out_dir / f"{stem}.jpg"
    annotated = draw_on_image(frame.copy(), dets)
    cv2.imwrite(str(draw_path), annotated)
    print(f"Annotated saved: {draw_path}")


if __name__ == "__main__":
    main()
