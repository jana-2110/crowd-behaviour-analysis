from ultralytics import YOLO

def load_yolo_model(model_name="yolov8n.pt"):
    """
    Loads the YOLOv8 model from Ultralytics.
    
    Args:
        model_name (str): The name of the model to load.
        
    Returns:
        model (YOLO): The loaded YOLO model.
    """
    print(f"Loading YOLO model: {model_name}...")
    try:
        model = YOLO(model_name)
        print("YOLO model loaded successfully.")
        return model
    except Exception as e:
        print(f"Error loading YOLO model: {e}")
        return None

if __name__ == "__main__":
    # Test loading
    load_yolo_model()
