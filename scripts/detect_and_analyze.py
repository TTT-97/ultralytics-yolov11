#!/usr/bin/env python3
"""
YOLO 检测 + Qwen 视觉分析
流程: 图片 → YOLO(精确框+标签) → Qwen(看图+检测结果 → 智能分析/纠错)
"""

import base64
import sys
from pathlib import Path

sys.path = [p for p in sys.path if Path(p).resolve().as_posix() != Path(__file__).resolve().parent.as_posix()]

import cv2
from openai import OpenAI
from ultralytics import YOLO

CLASS_NAMES = {0: "lost", 1: "move", 2: "normal", 3: "pole", 4: "transformer"}
COLORS = {0: (0, 0, 255), 1: (0, 255, 0), 2: (255, 0, 0), 3: (0, 255, 255), 4: (255, 0, 255)}

QWEN_URL = "http://localhost:8000/v1"
QWEN_MODEL = "qwen3.5-9b"
YOLO_MODEL = "v11s_best_v3.pt"
IMAGE_PATH = None  # set via CLI


def detect_and_draw(image_path, model_path=YOLO_MODEL, conf=0.3):
    """Run YOLO, return (annotated_image, detection_text, raw_dets)."""
    model = YOLO(model_path)
    frame = cv2.imread(str(image_path))
    if frame is None:
        raise FileNotFoundError(f"Cannot read {image_path}")

    results = model(frame, conf=conf, verbose=False)
    dets = []
    lines = []

    if results[0].boxes is not None:
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            conf_val = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            dets.append((cls_id, conf_val, x1, y1, x2, y2))

        # Sort by confidence desc
        dets.sort(key=lambda x: -x[1])

        for i, (cls_id, conf_val, x1, y1, x2, y2) in enumerate(dets, 1):
            name = CLASS_NAMES.get(cls_id, str(cls_id))
            color = COLORS.get(cls_id, (128, 128, 128))
            label = f"{name} {conf_val:.2f}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame, (x1, y1 - th - 4), (x1 + tw, y1), color, -1)
            cv2.putText(frame, label, (x1, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            lines.append(f"  #{i} {name} conf={conf_val:.3f} bbox=({x1},{y1},{x2},{y2})")

    # Build detection summary
    cls_counts = {}
    for d in dets:
        n = CLASS_NAMES.get(d[0], str(d[0]))
        cls_counts[n] = cls_counts.get(n, 0) + 1

    summary = f"Total: {len(dets)} detections. " + ", ".join(f"{k}={v}" for k, v in cls_counts.items()) if cls_counts else "Total: 0 detections."
    summary += "\n" + "\n".join(lines)

    return frame, summary, dets


def analyze_with_qwen(image_bgr, det_summary, question=None):
    """Send annotated image + detection summary to Qwen for analysis."""
    # Encode as JPEG base64
    _, jpg = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    img_b64 = base64.b64encode(jpg).decode()

    if question is None:
        prompt = f"""You are a power-grid equipment inspection assistant. I will show you an annotated image with YOLO detection boxes drawn on it.

Detection results:
{det_summary}

Please analyze:
1. Are there any obvious missed detections (objects that should be detected but aren't boxed)?
2. Are there any likely misclassifications (box label seems wrong for the object)?
3. Is the scene environment unusual (different from typical substation backgrounds)? Could this cause detection errors?
4. Any advice to improve detection quality?

Answer concisely, in Chinese (中文), under 300 chars if possible."""
    else:
        prompt = f"""Detection results from the annotated image:
{det_summary}

Question: {question}

Answer in Chinese, be concise."""

    client = OpenAI(base_url=QWEN_URL, api_key="EMPTY")
    resp = client.chat.completions.create(
        model=QWEN_MODEL,
        messages=[{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                {"type": "text", "text": prompt},
            ],
        }],
        max_tokens=512,
        temperature=1.0,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    return resp.choices[0].message.content


def main():
    import argparse
    parser = argparse.ArgumentParser(description="YOLO detect + Qwen visual analysis")
    parser.add_argument("--image", required=True, help="Input image path")
    parser.add_argument("--model", default=YOLO_MODEL, help="YOLO model path")
    parser.add_argument("--conf", type=float, default=0.3, help="Detection confidence threshold")
    parser.add_argument("--save", default=None, help="Save annotated image path")
    parser.add_argument("--qwen", default=QWEN_URL, help="Qwen API base URL")
    parser.add_argument("--question", default=None, help="Custom question about the image")
    parser.add_argument("--no-analyze", action="store_true", help="Only detect, skip Qwen")
    args = parser.parse_args()

    # 1. Detect
    print(f"[1/3] YOLO detecting on {args.image} ...")
    annotated, det_summary, dets = detect_and_draw(args.image, args.model, args.conf)
    print(f"  {det_summary.split(chr(10))[0]}")

    # 2. Save
    save_path = args.save or f"{Path(args.image).stem}_analyzed.jpg"
    cv2.imwrite(save_path, annotated)
    print(f"[2/3] Annotated image saved: {save_path}")

    if args.no_analyze:
        print("[3/3] Skipped Qwen analysis (--no-analyze).")
        return

    # 3. Qwen analysis
    print("[3/3] Qwen analyzing ...")
    try:
        # Resize large images for API (limit to ~1920px max dim)
        h, w = annotated.shape[:2]
        if max(h, w) > 1920:
            scale = 1920 / max(h, w)
            annotated = cv2.resize(annotated, (int(w * scale), int(h * scale)))

        analysis = analyze_with_qwen(annotated, det_summary, args.question)
        print(f"\n{'='*60}")
        print("Qwen 分析结果:")
        print(f"{'='*60}")
        print(analysis)
        print(f"{'='*60}")
    except Exception as e:
        print(f"Qwen 调用失败: {e}")


if __name__ == "__main__":
    main()
