#!/usr/bin/env python3
"""
纯 Qwen3.5-9B 目标检测：看图 → 输出 YOLO 格式标签
不依赖 YOLO，Qwen 直接判断图中目标位置和类别。
"""

import base64
import sys
from pathlib import Path

import cv2
from openai import OpenAI

QWEN_URL = "http://localhost:8000/v1"
QWEN_MODEL = "qwen3.5-9b"

CLASS_NAMES = {0: "lost", 1: "move", 2: "normal", 3: "pole", 4: "transformer"}
CLASS_IDS = {v: k for k, v in CLASS_NAMES.items()}

SYSTEM_PROMPT = """你是电力巡检目标检测器。分析图片，找出以下5类目标并输出YOLO格式标签。

=== 类别定义 ===

0 lost (空位/遗失):
  - 外观: 白色的水泥底座/基础垫,呈方形或矩形,表面裸露无箱子遮盖
  - 位置: 通常在地面
  - 关键特征: 有螺栓孔或预埋件,周围可能有正常箱子作对比
  - 与normal的区别: lost只有底座没有箱子,normal底座上有一个完整箱体

1 move (移位/歪斜):
  - 外观: 箱子在底座上但明显偏移,或箱子倾斜不水平
  - 关键特征: 箱子边缘与底座边缘不平行,存在明显错位
  - 与normal的区别: move的箱子与底座有错位,normal的箱子与底座完美对齐

2 normal (正常箱子):
  - 外观: 绿色/蓝色箱体,矩形,边角锐利
  - 表面: 平整,锐利的边缘,没有明显变形或损坏
  - 位置: 位于土地、草地上,箱子与底座边缘齐平
  - 这是最常见的类别

3 pole (电线杆):
  - 外观: 细长的竖直圆柱/圆锥,水泥或钢制
  - 尺寸: 高度远大于宽度,通常从图片底部延伸到顶部
  - 关键特征: 顶部可能有横担、绝缘子,杆体颜色为灰色/褐色

4 transformer (变压器):
  - 外观: 较大的电塔,为金属结构
  - 尺寸: 比pole更宽更大,底座通常为矩形
  - 关键特征: 散热鳍片和顶部套管是最明显标志

=== 坐标估算方法 ===

将图片在脑中分成3x3=9个等分区域:
  ┌─────┬─────┬─────┐
  │ 左上 │ 中上 │ 右上 │  ← y≈0.00-0.33
  ├─────┼─────┼─────┤
  │ 左中 │ 正中 │ 右中 │  ← y≈0.33-0.67
  ├─────┼─────┼─────┤
  │ 左下 │ 中下 │ 右下 │  ← y≈0.67-1.00
  └─────┴─────┴─────┘
    ↑       ↑       ↑
  x≈0-0.33 x≈0.33-0.67 x≈0.67-1.0

对于每个目标:
1. 先确定它在哪个格子(如"左中区域")
2. 再细化在该格子内的偏移量
3. 宽度=目标实际宽/图片总宽,高度=目标实际高/图片总高
4. 坐标值取0到1之间的小数,保留2-3位即可

=== 输出格式(严格执行) ===
每行一个目标: <类别ID> <x中心> <y中心> <宽度> <高度>
示例: 2 0.52 0.41 0.12 0.18

规则:
- 一个目标一行
- 只输出坐标行,不输出标题/序号/解释/markdown
- 如果没有检测到任何目标,只输出一个单词: NONE
- 宁可多检,不要漏检
- 不确定类别时选最接近的,不要跳过
"""


def detect_with_qwen(image_bgr, qwen_url=QWEN_URL, max_tokens=8192):
    """Send image to Qwen, get YOLO-format labels back."""
    h, w = image_bgr.shape[:2]

    # Resize to save vision tokens (max 800px — larger images burn tokens fast)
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
            "content": SYSTEM_PROMPT,
        }, {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                {"type": "text", "text": f"Image size: {w}x{h}. Detect all objects and output YOLO format labels."},
            ],
        }],
        max_tokens=max_tokens,
        temperature=0.1,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    msg = resp.choices[0].message
    reasoning = getattr(msg, "reasoning", "") or getattr(msg, "reasoning_content", "") or ""
    if reasoning:
        print(f"\n=== Reasoning ({len(reasoning)} chars) ===")
        print(reasoning[-500:])  # last 500 chars
        print("==============================\n")
    content = msg.content or ""
    if not content.strip() and reasoning:
        print("WARNING: thinking consumed all tokens, content is empty. Try increasing --max-tokens.")
    return content, (h, w)


def parse_detections(text):
    """Parse Qwen output into list of (cls_id, x, y, w, h) normalized."""
    dets = []
    if not text:
        return dets
    for line in text.strip().split("\n"):
        line = line.strip()
        if not line or line.upper() == "NONE":
            continue
        if "no obj" in line.lower():
            continue
        parts = line.split()
        if len(parts) >= 5:
            try:
                cls_id = int(parts[0])
                x, y, w_box, h_box = map(float, parts[1:5])
                if cls_id in CLASS_NAMES and 0 <= x <= 1 and 0 <= y <= 1:
                    dets.append((cls_id, x, y, w_box, h_box))
            except (ValueError, IndexError):
                continue
    return dets


def draw_on_image(image_bgr, dets):
    """Draw bounding boxes on image from parsed detections."""
    h, w = image_bgr.shape[:2]
    colors = {0: (0, 0, 255), 1: (0, 255, 0), 2: (255, 0, 0), 3: (0, 255, 255), 4: (255, 0, 255)}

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
    parser = argparse.ArgumentParser(description="Qwen3.5-9B object detection → YOLO labels")
    parser.add_argument("--image", required=True, help="Input image path")
    parser.add_argument("--draw", default=None, help="Save annotated image (optional)")
    parser.add_argument("--labels", default=None, help="Save labels to .txt file")
    parser.add_argument("--qwen", default=QWEN_URL, help="Qwen API URL")
    parser.add_argument("--out-dir", default="qwen_output", help="Output directory (default: qwen_output)")
    parser.add_argument("--max-tokens", type=int, default=8192, help="Max tokens for Qwen response (default: 8192)")
    args = parser.parse_args()

    # Create output directory
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading image: {args.image}")
    frame = cv2.imread(args.image)
    if frame is None:
        print(f"ERROR: Cannot read {args.image}")
        sys.exit(1)

    orig_h, orig_w = frame.shape[:2]
    print(f"Image size: {orig_w}x{orig_h}")
    print(f"Output dir: {out_dir}")
    print("Detecting with Qwen3.5-9B ...")

    raw_output, (resized_h, resized_w) = detect_with_qwen(frame, args.qwen, args.max_tokens)

    print(f"\n=== Qwen Raw Output ===")
    print(raw_output)
    print(f"=======================")

    dets = parse_detections(raw_output)

    stem = Path(args.image).stem

    if not dets:
        print("\nNo objects detected or failed to parse output.")
    else:
        print(f"\nDetected {len(dets)} objects:")
        cls_counts = {}
        for cls_id, cx, cy, bw, bh in dets:
            name = CLASS_NAMES[cls_id]
            cls_counts[name] = cls_counts.get(name, 0) + 1
            print(f"  {name:12s}  cx={cx:.4f}  cy={cy:.4f}  w={bw:.4f}  h={bh:.4f}")

        print(f"\nSummary: " + ", ".join(f"{k}={v}" for k, v in cls_counts.items()))

        # Save labels
        labels_path = args.labels or out_dir / f"{stem}.txt"
        lines = [f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for c, x, y, w, h in dets]
        with open(labels_path, "w") as f:
            f.write("\n".join(lines))
        print(f"Labels saved: {labels_path}")

        # Draw
        draw_path = args.draw or out_dir / f"{stem}.jpg"
        annotated = draw_on_image(frame.copy(), dets)
        cv2.imwrite(str(draw_path), annotated)
        print(f"Annotated image saved: {draw_path}")


if __name__ == "__main__":
    main()
