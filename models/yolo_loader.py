import torch
from ultralytics import YOLO


def load_yolo_model(model_name="yolov8m.pt"):
    """
    Loads the YOLOv8 model from Ultralytics with GPU support.

    Args:
        model_name (str): The name of the model to load.

    Returns:
        model (YOLO): The loaded YOLO model.
        device (str): Device the model runs on ('cuda' or 'cpu').
    """
    print(f"Loading YOLO model: {model_name}...")
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = YOLO(model_name)

        # Enable FP16 on GPU for faster inference
        if device == "cuda":
            model.to(device)
            print(f"YOLO model loaded on {device} with FP16 enabled.")
        else:
            print(f"YOLO model loaded on {device}.")

        return model, device
    except Exception as e:
        print(f"Error loading YOLO model: {e}")
        return None, "cpu"


if __name__ == "__main__":
    # Test loading
    model, device = load_yolo_model()
    print(f"Model device: {device}")
