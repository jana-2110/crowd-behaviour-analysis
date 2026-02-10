import torch
from transformers import CLIPProcessor, CLIPModel

def load_clip_model(model_name="openai/clip-vit-base-patch32"):
    """
    Loads the CLIP model and processor from Hugging Face.
    
    Args:
        model_name (str): The name of the model to load.
        
    Returns:
        model (CLIPModel): The loaded CLIP model.
        processor (CLIPProcessor): The loaded CLIP processor.
        device (str): The device usage (cuda or cpu).
    """
    print(f"Loading CLIP model: {model_name}...")
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = CLIPModel.from_pretrained(model_name).to(device)
        processor = CLIPProcessor.from_pretrained(model_name)
        print(f"Model loaded successfully on {device}.")
        return model, processor, device
    except Exception as e:
        print(f"Error loading model: {e}")
        return None, None, None

if __name__ == "__main__":
    # Test loading
    load_clip_model()
