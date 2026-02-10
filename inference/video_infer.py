import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
import sys
import os
import shutil

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models.clip_loader import load_clip_model
from utils.frame_extractor import extract_frames

BEHAVIORS = [
    "people walking normally",
    "crowd running in panic",
    "people fighting in public",
    "people standing and talking",
    "queue formation",
    "crowd dispersing suddenly"
]

def analyze_video(video_path, model, processor, device):
    """
    Analyzes a video to detect crowd behavior.
    """
    temp_folder = "temp_frames"
    
    print(f"Extracting frames from {video_path}...")
    frame_paths = extract_frames(video_path, temp_folder, interval_sec=1)
    
    if not frame_paths:
        print("No frames extracted.")
        return

    print(f"Analyzing {len(frame_paths)} frames...")
    
    results = {}
    
    for frame_path in frame_paths:
        try:
            image = Image.open(frame_path)
            inputs = processor(text=BEHAVIORS, images=image, return_tensors="pt", padding=True).to(device)

            with torch.no_grad():
                outputs = model(**inputs)
            
            logits_per_image = outputs.logits_per_image
            probs = logits_per_image.softmax(dim=1)

            top_prob, top_label_idx = probs.topk(1, dim=1)
            detected_behavior = BEHAVIORS[top_label_idx.item()]
            
            if detected_behavior not in results:
                results[detected_behavior] = 0
            results[detected_behavior] += 1
            
            print(f"Frame {os.path.basename(frame_path)}: {detected_behavior} ({top_prob.item():.4f})")
            
        except Exception as e:
            print(f"Error processing frame {frame_path}: {e}")

    # Clean up temp frames
    shutil.rmtree(temp_folder)
    
    if results:
        most_frequent_behavior = max(results, key=results.get)
        print(f"\nMost Frequent Detected Behavior: {most_frequent_behavior}")
    else:
        print("\nNo behavior detected.")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python inference/video_infer.py <video_path>")
        sys.exit(1)

    video_path = sys.argv[1]
    
    model, processor, device = load_clip_model()
    if model:
        analyze_video(video_path, model, processor, device)
