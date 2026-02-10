import cv2
import os

def extract_frames(video_path, output_folder, interval_sec=1):
    """
    Extracts frames from a video at a specified interval.

    Args:
        video_path (str): Path to the input video file.
        output_folder (str): Folder to save extracted frames.
        interval_sec (int): unexpected interval in seconds to extract frames.

    Returns:
        List of paths to extracted frames.
    """
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return []

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_interval = int(fps * interval_sec)
    
    frame_paths = []
    count = 0
    frame_id = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if count % frame_interval == 0:
            frame_name = os.path.join(output_folder, f"frame_{frame_id:04d}.jpg")
            cv2.imwrite(frame_name, frame)
            frame_paths.append(frame_name)
            frame_id += 1
        
        count += 1

    cap.release()
    print(f"Extracted {len(frame_paths)} frames from {video_path}")
    return frame_paths
