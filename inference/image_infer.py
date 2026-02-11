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


def analyze_image(image_path, model, processor, device):
    """
    Analyzes an image to detect crowd behavior using CLIP.
    """
    try:
        image = Image.open(image_path)
    except Exception as e:
        print(f"Error opening image {image_path}: {e}")
        return None

    inputs = processor(text=BEHAVIORS, images=image, return_tensors="pt", padding=True).to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    logits_per_image = outputs.logits_per_image
    probs = logits_per_image.softmax(dim=1)

    # Get all probabilities for a full breakdown
    top_prob, top_label_idx = probs.topk(1, dim=1)

    detected_behavior = BEHAVIORS[top_label_idx.item()]
    confidence = top_prob.item()

    return detected_behavior, confidence


def detect_persons(image_path, yolo_model, yolo_device, confidence=0.3):
    """
    Detects persons in an image using YOLOv8 with GPU support.
    """
    results = yolo_model(
        image_path,
        verbose=False,
        conf=confidence,
        device=yolo_device,
        half=(yolo_device == "cuda")
    )

    person_count = 0
    image = cv2.imread(image_path)

    for result in results:
        boxes = result.boxes
        for box in boxes:
            cls = int(box.cls[0])
            if cls == 0:  # Person class in COCO
                person_count += 1
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f"Person {conf:.0%}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(image, (x1, y1 - th - 8), (x1 + tw, y1), (0, 255, 0), -1)
                cv2.putText(image, label, (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

    output_path = "annotated_" + os.path.basename(image_path)
    cv2.imwrite(output_path, image)
    print(f"Annotated image saved to {output_path}")

    return person_count


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python inference/image_infer.py <image_path>")
        sys.exit(1)

    image_path = sys.argv[1]

    # Load models
    clip_model, clip_processor, clip_device = load_clip_model()
    yolo_model, yolo_device = load_yolo_model()

    print(f"\nAnalyzing image: {image_path}")

    # YOLO Inference
    if yolo_model:
        person_count = detect_persons(image_path, yolo_model, yolo_device)
        print(f"Person Count: {person_count}")

    # CLIP Inference
    if clip_model:
        result = analyze_image(image_path, clip_model, clip_processor, clip_device)
        if result:
            behavior, score = result
            print(f"Detected Behavior: {behavior}")
            print(f"Confidence Score: {score:.4f}")
        else:
            print("Failed to analyze image with CLIP.")
