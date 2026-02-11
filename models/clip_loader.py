import torch
from transformers import CLIPProcessor, CLIPModel


def load_clip_model(model_name="openai/clip-vit-base-patch32"):
    """
    Loads the CLIP model and processor from Hugging Face with FP16 support.

    Args:
        model_name (str): The name of the model to load.

    Returns:
        model (CLIPModel): The loaded CLIP model.
        processor (CLIPProcessor): The loaded CLIP processor.
        device (str): The device used (cuda or cpu).
    """
    print(f"Loading CLIP model: {model_name}...")
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = CLIPModel.from_pretrained(model_name)

        # Use FP16 on GPU for faster inference
        if device == "cuda":
            model = model.half()

        model = model.to(device)
        processor = CLIPProcessor.from_pretrained(model_name)
        print(f"CLIP model loaded on {device}{'  (FP16)' if device == 'cuda' else ''}.")
        return model, processor, device
    except Exception as e:
        print(f"Error loading CLIP model: {e}")
        return None, None, None


if __name__ == "__main__":
    # Test loading
    load_clip_model()
