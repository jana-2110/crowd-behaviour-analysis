import cv2
import os
import numpy as np


def extract_frames(video_path, interval_sec=1):
    """
    Extracts frames from a video at a specified interval as in-memory numpy arrays.
    No disk I/O — frames stay in memory for faster processing.

    Args:
        video_path (str): Path to the input video file.
        interval_sec (int): Interval in seconds between extracted frames.

    Returns:
        frames (list[np.ndarray]): List of BGR frames as numpy arrays.
        fps (float): Original video FPS.
        frame_size (tuple): (width, height) of the video frames.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return [], 0, (0, 0)

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_interval = max(1, int(fps * interval_sec))

    frames = []
    count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if count % frame_interval == 0:
            frames.append(frame)

        count += 1

    cap.release()
    print(f"Extracted {len(frames)} frames from {video_path} (total: {total_frames}, interval: {interval_sec}s)")
    return frames, fps, (width, height)


def extract_frames_to_disk(video_path, output_folder, interval_sec=1):
    """
    Extracts frames from a video and saves them to disk (legacy behavior).

    Args:
        video_path (str): Path to the input video file.
        output_folder (str): Folder to save extracted frames.
        interval_sec (int): Interval in seconds between extracted frames.

    Returns:
        List of paths to extracted frames.
    """
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    frames, fps, _ = extract_frames(video_path, interval_sec)

    frame_paths = []
    for i, frame in enumerate(frames):
        frame_name = os.path.join(output_folder, f"frame_{i:04d}.jpg")
        cv2.imwrite(frame_name, frame)
        frame_paths.append(frame_name)

    print(f"Saved {len(frame_paths)} frames to {output_folder}")
    return frame_paths
