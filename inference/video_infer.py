import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
import sys
import os
import shutil

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models.clip_loader import load_clip_model
from models.yolo_loader import load_yolo_model
from utils.frame_extractor import extract_frames
import cv2
import numpy as np

BEHAVIORS = [
    "people walking normally",
    "crowd running in panic",
    "people fighting in public",
    "people standing and talking",
    "queue formation",
    "crowd dispersing suddenly"
]

def analyze_video(video_path, clip_model, clip_processor, clip_device, yolo_model):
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
    person_counts = []
    
    # Initialize Video Writer
    first_frame = cv2.imread(frame_paths[0])
    height, width, layers = first_frame.shape
    size = (width, height)
    output_video_path = f"output_{os.path.basename(video_path)}"
    out = cv2.VideoWriter(output_video_path, cv2.VideoWriter_fourcc(*'mp4v'), 1, size)
    
    for frame_path in frame_paths:
        try:
            # --- YOLO Inference ---
            if yolo_model:
                yolo_results = yolo_model(frame_path, verbose=False)
                person_count = 0
                
                # Load image for annotation
                image_cv = cv2.imread(frame_path)
                
                for result in yolo_results:
                    boxes = result.boxes
                    for box in boxes:
                        cls = int(box.cls[0])
                        if cls == 0: # Person
                            person_count += 1
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            cv2.rectangle(image_cv, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                person_counts.append(person_count)
                
                # Overwrite frame with annotated version
                cv2.imwrite(frame_path, image_cv)
                
                # Write to video
                out.write(image_cv)
            else:
                 # If no YOLO, just read and write original frame (or CLIP annotated if we added that)
                 img = cv2.imread(frame_path)
                 out.write(img)
            
            # --- CLIP Inference ---
            image = Image.open(frame_path)
            inputs = clip_processor(text=BEHAVIORS, images=image, return_tensors="pt", padding=True).to(clip_device)

            with torch.no_grad():
                outputs = clip_model(**inputs)
            
            logits_per_image = outputs.logits_per_image
            probs = logits_per_image.softmax(dim=1)

            top_prob, top_label_idx = probs.topk(1, dim=1)
            detected_behavior = BEHAVIORS[top_label_idx.item()]
            
            if detected_behavior not in results:
                results[detected_behavior] = 0
            results[detected_behavior] += 1
            
            p_count_str = f", Persons: {person_count}" if yolo_model else ""
            print(f"Frame {os.path.basename(frame_path)}: {detected_behavior} ({top_prob.item():.4f}){p_count_str}")
            
        except Exception as e:
            print(f"Error processing frame {frame_path}: {e}")

    # Release video writer
    out.release()
    print(f"Output video saved to {output_video_path}")

    # Clean up temp frames (DISABLE for debugging if needed, but keeping enabled)
    shutil.rmtree(temp_folder)
    
    print("-" * 30)
    if results:
        most_frequent_behavior = max(results, key=results.get)
        print(f"Most Frequent Detected Behavior: {most_frequent_behavior}")
    else:
        print("No behavior detected.")
        
    if person_counts:
        avg_persons = sum(person_counts) / len(person_counts)
        print(f"Average Person Count: {avg_persons:.1f}")
        print(f"Max Person Count: {max(person_counts)}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python inference/video_infer.py <video_path>")
        sys.exit(1)

    video_path = sys.argv[1]
    
    clip_model, clip_processor, clip_device = load_clip_model()
    yolo_model = load_yolo_model()
    
    if clip_model:
        analyze_video(video_path, clip_model, clip_processor, clip_device, yolo_model)
