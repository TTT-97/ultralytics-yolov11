#!/usr/bin/env python3
"""
Real-time detection comparison: v8s vs v11s side-by-side on the same video.
Output: comparison video + per-frame FPS log.

Stream mode: add --stream 8888, open http://<server-ip>:8888 in browser.
"""

import argparse
import sys
import time
import threading
from pathlib import Path
from http.server import HTTPServer, BaseHTTPRequestHandler

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path = [p for p in sys.path
            if Path(p).resolve().as_posix() != PROJECT_ROOT.as_posix()]

from ultralytics import YOLO

# Class colors (BGR) — consistent for both models
COLORS = {
    0: (0, 0, 255),     # lost       red
    1: (0, 255, 0),     # move       green
    2: (255, 0, 0),     # normal     blue
    3: (0, 255, 255),   # pole       yellow
    4: (255, 0, 255),   # transformer purple
}
CLASS_NAMES = {0: "lost", 1: "move", 2: "normal", 3: "pole", 4: "transformer"}

# Shared between main thread and stream server
_STREAM_FRAME = None
_STREAM_LOCK = threading.Lock()


class MJPEGHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            while True:
                with _STREAM_LOCK:
                    if _STREAM_FRAME is None:
                        continue
                    _, jpg = cv2.imencode(".jpg", _STREAM_FRAME, [cv2.IMWRITE_JPEG_QUALITY, 80])
                self.wfile.write(b"--frame\r\n")
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", len(jpg))
                self.end_headers()
                self.wfile.write(jpg)
                self.wfile.write(b"\r\n")
                time.sleep(0.03)
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, fmt, *args):
        pass  # suppress logs


def start_stream(port):
    """Start MJPEG HTTP server in a background thread."""
    def _run():
        server = HTTPServer(("0.0.0.0", port), MJPEGHandler)
        print(f"  Stream: http://192.168.4.80:{port}  (open in browser)")
        server.serve_forever()
    t = threading.Thread(target=_run, daemon=True)
    t.start()


def draw_boxes(frame, results, color_map, conf_thres=0.3):
    """Draw YOLO detections on frame. Returns (frame, total_count, per_class_counts dict)."""
    count = 0
    cls_tally = {k: 0 for k in CLASS_NAMES}
    if results[0].boxes is None:
        return frame, 0, cls_tally

    for box in results[0].boxes:
        conf = float(box.conf[0])
        if conf < conf_thres:
            continue
        cls_id = int(box.cls[0])
        cls_tally[cls_id] = cls_tally.get(cls_id, 0) + 1
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        color = color_map.get(cls_id, (128, 128, 128))
        label = f"{CLASS_NAMES.get(cls_id, str(cls_id))} {conf:.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, y1 - th - 4), (x1 + tw, y1), color, -1)
        cv2.putText(frame, label, (x1, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        count += 1

    return frame, count, cls_tally


def main():
    parser = argparse.ArgumentParser(description="Side-by-side detection comparison")
    parser.add_argument("--model-a", default="v8s_best_v4.pt", help="Model A path")
    parser.add_argument("--model-b", default="v11s_best.pt", help="Model B path")
    parser.add_argument("--source", required=True, help="Video file, webcam (0), or RTSP URL")
    parser.add_argument("--device", default="0")
    parser.add_argument("--conf", type=float, default=0.3, help="Confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--save", default=None, help="Save output video path (e.g. compare.mp4)")
    parser.add_argument("--no-display", action="store_true", help="Skip GUI (for headless servers)")
    parser.add_argument("--stream", type=int, default=0, help="HTTP MJPEG stream port (e.g. 8888)")
    parser.add_argument("--max-frames", type=int, default=0, help="Max frames to process (0=all)")
    args = parser.parse_args()

    # Load models
    print(f"Loading Model A: {args.model_a}")
    model_a = YOLO(args.model_a)
    print(f"Loading Model B: {args.model_b}")
    model_b = YOLO(args.model_b)

    # Open video source
    src = args.source
    if src.isdigit():
        src = int(src)
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"ERROR: Cannot open {args.source}")
        sys.exit(1)

    fps_in = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video: {w}x{h} @ {fps_in:.1f} FPS, {total_frames} frames")

    if args.stream:
        start_stream(args.stream)

    # Video writer (side-by-side: 2x width)
    writer = None
    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.save, fourcc, fps_in, (w * 2, h + 60))
        print(f"Saving to: {args.save}")

    # Stats
    times_a, times_b = [], []
    counts_a, counts_b = [], []
    class_counts_a = {k: [] for k in CLASS_NAMES}  # per-class dets per frame
    class_counts_b = {k: [] for k in CLASS_NAMES}
    frame_idx = 0

    print("\nRunning... Press 'q' to quit.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if args.max_frames and frame_idx >= args.max_frames:
            break

        # Model A inference
        t0 = time.time()
        r_a = model_a(frame, imgsz=args.imgsz, device=args.device, verbose=False, conf=args.conf)
        t_a = time.time() - t0

        # Model B inference
        t0 = time.time()
        r_b = model_b(frame, imgsz=args.imgsz, device=args.device, verbose=False, conf=args.conf)
        t_b = time.time() - t0

        times_a.append(t_a)
        times_b.append(t_b)

        # Draw results
        frame_a = frame.copy()
        frame_b_copy = frame.copy()
        frame_a, cnt_a, cls_a = draw_boxes(frame_a, r_a, COLORS, args.conf)
        frame_b_copy, cnt_b, cls_b = draw_boxes(frame_b_copy, r_b, COLORS, args.conf)
        counts_a.append(cnt_a)
        counts_b.append(cnt_b)
        for cid in CLASS_NAMES:
            class_counts_a[cid].append(cls_a[cid] if isinstance(cls_a, dict) else 0)
            class_counts_b[cid].append(cls_b[cid] if isinstance(cls_b, dict) else 0)

        # HUD bar
        hud = np.zeros((60, w * 2, 3), dtype=np.uint8)
        avg_fps_a = 1.0 / (sum(times_a[-30:]) / min(30, len(times_a))) if times_a else 0
        avg_fps_b = 1.0 / (sum(times_b[-30:]) / min(30, len(times_b))) if times_b else 0

        # Model name + FPS + detections
        hud_left = f"[A] v8s  |  FPS: {avg_fps_a:5.1f}  |  Detections: {cnt_a:3d}"
        hud_right = f"[B] v11s |  FPS: {avg_fps_b:5.1f}  |  Detections: {cnt_b:3d}"
        cv2.putText(hud, hud_left, (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(hud, hud_right, (w + 10, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        # Divider line
        cv2.line(hud, (w, 0), (w, 60), (100, 100, 100), 2)

        # Side-by-side
        panel = np.vstack([hud, np.hstack([frame_a, frame_b_copy])])

        if args.stream:
            global _STREAM_FRAME
            with _STREAM_LOCK:
                _STREAM_FRAME = panel.copy()

        if writer:
            writer.write(panel)

        if not args.no_display:
            display_h = min(panel.shape[0], 900)
            scale = display_h / panel.shape[0]
            display = cv2.resize(panel, (int(panel.shape[1] * scale), display_h))
            cv2.imshow("Left: v8s  |  Right: v11s  |  Press Q to quit", display)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        frame_idx += 1
        if frame_idx % 100 == 0:
            print(f"  Frame {frame_idx}/{total_frames}  "
                  f"v8s: {avg_fps_a:.1f} FPS  v11s: {avg_fps_b:.1f} FPS  "
                  f"dets: {cnt_a}/{cnt_b}")

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    # Summary
    if times_a:
        avg_fps_a = 1.0 / np.mean(times_a)
        avg_fps_b = 1.0 / np.mean(times_b)
        avg_det_a = np.mean(counts_a)
        avg_det_b = np.mean(counts_b)
        total_det_a = sum(counts_a)
        total_det_b = sum(counts_b)

        print(f"\n{'='*60}")
        print(f"  COMPARISON SUMMARY  ({frame_idx} frames)")
        print(f"{'='*60}")
        print(f"  {'':20s}  {'v8s (A)':>12s}  {'v11s (B)':>12s}  {'Diff':>10s}")
        print(f"  {'-'*56}")
        print(f"  {'Avg FPS':20s}  {avg_fps_a:12.1f}  {avg_fps_b:12.1f}  {avg_fps_b-avg_fps_a:+10.1f}")
        print(f"  {'Avg ms/frame':20s}  {np.mean(times_a)*1000:12.1f}  {np.mean(times_b)*1000:12.1f}  "
              f"{(np.mean(times_b)-np.mean(times_a))*1000:+10.1f}")
        print(f"  {'Avg dets/frame':20s}  {avg_det_a:12.2f}  {avg_det_b:12.2f}  {avg_det_b-avg_det_a:+10.2f}")
        print(f"  {'Total detections':20s}  {total_det_a:12d}  {total_det_b:12d}  {total_det_b-total_det_a:+10d}")

        print(f"\n  Per-Class Avg Detections per Frame:")
        print(f"  {'Class':15s}  {'v8s (A)':>10s}  {'v11s (B)':>10s}")
        print(f"  {'-'*39}")
        for cid in sorted(CLASS_NAMES.keys()):
            name = CLASS_NAMES[cid]
            avg_a = np.mean(class_counts_a[cid])
            avg_b = np.mean(class_counts_b[cid])
            print(f"  {name:15s}  {avg_a:10.3f}  {avg_b:10.3f}")

        print(f"{'='*60}")


if __name__ == "__main__":
    main()
