# Crowd Behavior Analysis

![Python Version](https://img.shields.io/badge/python-3.8%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Model](https://img.shields.io/badge/model-OpenAI%20CLIP-orange)

Detect and classify different human crowd behaviors from images or video frames using a pre-trained **Vision-Language Model (CLIP)** without training from scratch.

## 🚀 Features

-   **Zero-Shot Classification**: Uses natural language descriptions to detect behaviors.
-   **Object Detection**: Uses **YOLOv8** to detect and count individuals in the crowd.
-   **Multi-Modal**: Works on both images and video frames.
-   **No Retraining Required**: Leverages the pre-trained knowledge of CLIP and YOLOv8.
-   **Easy to Use**: Simple command-line interface for inference.

## 📂 Project Structure

```bash
📦 crowd-behaviour-analysis
├── 📂 data/             # Directory for input images/videos
├── 📂 inference/        # Inference scripts
│   ├── image_infer.py   # Analyze single images (CLIP + YOLO)
│   └── video_infer.py   # Analyze video files (CLIP + YOLO frame-by-frame)
├── 📂 models/           # Model loading utilities (CLIP, YOLO)
├── 📂 utils/            # Helper scripts (e.g., frame extraction)
├── requirements.txt     # Python dependencies
└── README.md            # Project documentation
```

## 🛠️ Setup

### Prerequisites

-   Python 3.8 or higher
-   Pip

### Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/jana-2110/crowd-behaviour-analysis.git
    cd crowd-behaviour-analysis
    ```

2.  **Create and Activate Virtual Environment:**

    -   **Windows (PowerShell):**
        ```powershell
        python -m venv venv
        .\venv\Scripts\activate
        ```
    -   **Linux/Mac:**
        ```bash
        python3 -m venv venv
        source venv/bin/activate
        ```

3.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

## ⚙️ Configuration (Optional)

To avoid rate limits when downloading models from Hugging Face, you can set your `HF_TOKEN` environment variable.

-   **Windows (PowerShell):** `$env:HF_TOKEN = "your_token_here"`
-   **Linux/Mac:** `export HF_TOKEN="your_token_here"`

## 💻 Usage

### Image Inference

Analyze a single image:
```bash
python inference/image_infer.py "data/sample_image.jpg"
```
This will output the detected behavior and the count of persons. It will also save an annotated image as `annotated_<filename>`.

### Video Inference

Analyze a video file:

```bash
python inference/video_infer.py "data/sample_video.mp4"
```
This will process the video frame-by-frame, outputting behavior and person counts for each frame. **It also saves an annotated video file named `output_<original_filename>.mp4`** in the same directory. Finally, it prints a summary of the most frequent behavior and average crowd size.

## 🔍 Supported Behaviors

The system currently detects the following top-level behaviors:

-   🚶 **People walking normally**
-   🏃 **Crowd running in panic**
-   👊 **People fighting in public**
-   🗣️ **People standing and talking**
-   Queue formation
-   Crowd dispersing suddenly

## 🧠 Technical Details

This project uses a hybrid approach:
1.  **OpenAI's CLIP (openai/clip-vit-base-patch32)**: For zero-shot behavior classification. CLIP (Contrastive Language-Image Pre-Training) matches images to natural language descriptions.
2.  **YOLOv8 (Ultralytics)**: For object detection (specifically persons) to estimate crowd density and location.

## 🚧 Limitations & Future Work

-   **Accuracy**: Dependent on the pre-trained CLIP model's general knowledge.
-   **Performance**: Video processing is frame-by-frame and may not be real-time on CPU.
-   **Future Improvements**:
    -   Fine-tune CLIP on a specific crowd behavior dataset.
    -   Implement a GUI for easier usage.
    -   Optimize for GPU inference.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.