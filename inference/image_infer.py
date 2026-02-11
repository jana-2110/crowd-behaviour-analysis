import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
import sys
import os

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models.clip_loader import load_clip_model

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
    Analyzes an image to detect crowd behavior.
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

    # Get the highest probability
    top_prob, top_label_idx = probs.topk(1, dim=1)
    
    detected_behavior = BEHAVIORS[top_label_idx.item()]
    confidence = top_prob.item()

    return detected_behavior, confidence

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python inference/image_infer.py <image_path>")
        sys.exit(1)

    image_path = sys.argv[1]
    
    model, processor, device = load_clip_model()
    if model:
    if model:
        result = analyze_image(image_path, model, processor, device)
        if result:
            behavior, score = result
            print(f"\nDetected Behavior: {behavior}")
            print(f"Confidence Score: {score:.4f}")
        else:
            print("Failed to analyze image.")
