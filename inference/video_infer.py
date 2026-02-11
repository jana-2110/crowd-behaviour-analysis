import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
import sys
import os
import cv2
import numpy as np

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models.clip_loader import load_clip_model
from models.yolo_loader import load_yolo_model

BEHAVIORS = [
    "people walking normally",
    "crowd running in panic",
    "people fighting in public",
    "people standing and talking",
    "queue formation",
    "crowd dispersing suddenly"
]


def draw_label(frame, text, x, y, bg_color=(0, 255, 0), text_color=(0, 0, 0), font_scale=0.5, thickness=1):
    """Draws a label with a filled background above a point."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
    cv2.rectangle(frame, (x, y - th - 8), (x + tw + 4, y), bg_color, -1)
    cv2.putText(frame, text, (x + 2, y - 5), font, font_scale, text_color, thickness)


def analyze_video(video_path, clip_model, clip_processor, clip_device, yolo_model, yolo_device,
                  confidence=0.3, clip_interval_sec=1):
    """
    Analyzes a video frame-by-frame for smooth output.
    - YOLO runs on every frame for person detection.
    - CLIP runs every `clip_interval_sec` seconds and the behavior label persists across frames.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    clip_interval = max(1, int(fps * clip_interval_sec))

    output_video_path = f"output_{os.path.basename(video_path)}"
    out = cv2.VideoWriter(output_video_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

    print(f"Processing {total_frames} frames at {fps:.1f} FPS...")
    print(f"CLIP analysis every {clip_interval_sec}s ({clip_interval} frames)")

    results = {}
    person_counts = []
    current_behavior = "Analyzing..."
    current_behavior_conf = 0.0
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        annotated = frame.copy()
        person_count = 0

        # --- YOLO: run on every frame ---
        if yolo_model:
            yolo_results = yolo_model(
                frame, verbose=False, conf=confidence,
                device=yolo_device, half=(yolo_device == "cuda")
            )
            for result in yolo_results:
                for box in result.boxes:
                    cls = int(box.cls[0])
                    if cls == 0:  # Person
                        person_count += 1
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        conf = float(box.conf[0])
                        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        draw_label(annotated, f"{current_behavior} {conf:.0%}", x1, y1)

            person_counts.append(person_count)

        # --- CLIP: run at interval, persist label across frames ---
        if frame_idx % clip_interval == 0:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(frame_rgb)
            inputs = clip_processor(text=BEHAVIORS, images=pil_image, return_tensors="pt", padding=True).to(clip_device)

            with torch.no_grad():
                outputs = clip_model(**inputs)

            probs = outputs.logits_per_image.softmax(dim=1)
            top_prob, top_idx = probs.topk(1, dim=1)
            current_behavior = BEHAVIORS[top_idx.item()]
            current_behavior_conf = top_prob.item()

            if current_behavior not in results:
                results[current_behavior] = 0
            results[current_behavior] += 1

        # --- Draw behavior overlay (top-left banner) ---
        banner_text = f"Behavior: {current_behavior} ({current_behavior_conf:.0%})"
        count_text = f"Persons: {person_count}"

        # Semi-transparent dark banner
        overlay = annotated.copy()
        cv2.rectangle(overlay, (0, 0), (width, 60), (30, 30, 30), -1)
        cv2.addWeighted(overlay, 0.7, annotated, 0.3, 0, annotated)

        cv2.putText(annotated, banner_text, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 200), 2)
        cv2.putText(annotated, count_text, (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        out.write(annotated)

        # Progress (print every 2 seconds of video)
        if frame_idx % (int(fps) * 2) == 0:
            pct = (frame_idx / total_frames) * 100
            print(f"  Progress: {frame_idx}/{total_frames} ({pct:.0f}%)")

        frame_idx += 1

    cap.release()
    out.release()

    print(f"\nOutput video saved to {output_video_path}")
    print(f"Total frames processed: {frame_idx}")
    print("-" * 40)

    if results:
        print("Behavior Breakdown:")
        for behavior, count in sorted(results.items(), key=lambda x: -x[1]):
            print(f"  {behavior}: {count} clips")

    if person_counts:
        avg = sum(person_counts) / len(person_counts)
        print(f"\nPerson Count — Avg: {avg:.1f}, Max: {max(person_counts)}, Min: {min(person_counts)}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run video inference with YOLO and CLIP.")
    parser.add_argument("video_path", type=str, help="Path to the input video file.")
    parser.add_argument("--model", type=str, default="yolov8m.pt", help="YOLO model to use.")
    parser.add_argument("--confidence", type=float, default=0.3, help="YOLO detection confidence threshold.")
    parser.add_argument("--clip-interval", type=float, default=1.0, help="Seconds between CLIP analysis (default: 1s).")

    args = parser.parse_args()

    clip_model, clip_processor, clip_device = load_clip_model()
    yolo_model, yolo_device = load_yolo_model(args.model)

    if clip_model:
        analyze_video(args.video_path, clip_model, clip_processor, clip_device,
                       yolo_model, yolo_device, confidence=args.confidence,
                       clip_interval_sec=args.clip_interval)
