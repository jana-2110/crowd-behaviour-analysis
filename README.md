# Crowd Behavior Analysis

![Python Version](https://img.shields.io/badge/python-3.8%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Model](https://img.shields.io/badge/model-OpenAI%20CLIP-orange)
![YOLO](https://img.shields.io/badge/detection-YOLOv8m-red)

Detect and classify crowd behaviors from images and videos using **CLIP** (zero-shot classification) and **YOLOv8** (person detection) — no training required.

## 🚀 Features

-   **Zero-Shot Behavior Classification** — CLIP matches frames to natural language behavior descriptions
-   **Person Detection & Counting** — YOLOv8m detects and counts individuals with bounding boxes
-   **Smooth Video Output** — processes every frame at original FPS with behavior + person labels overlaid
-   **GPU + FP16 Acceleration** — auto-detects CUDA for faster inference
-   **In-Memory Processing** — no temporary files, frames stay in memory
-   **CLI Interface** — simple command-line usage with configurable options

## 📂 Project Structure

```
📦 crowd-behaviour-analysis
├── 📂 inference/
│   ├── image_infer.py       # Single image analysis (CLIP + YOLO)
│   └── video_infer.py       # Video analysis with smooth annotated output
├── 📂 models/
│   ├── clip_loader.py       # CLIP model loader (FP16 on GPU)
│   └── yolo_loader.py       # YOLO model loader (GPU auto-detection)
├── 📂 utils/
│   └── frame_extractor.py   # In-memory frame extraction
├── 📂 test video/           # Place test videos here
├── yolov8m.pt               # YOLOv8 Medium model weights
├── requirements.txt
└── README.md
```

## 🛠️ Setup

### Prerequisites

-   Python 3.8+
-   Pip

### Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/jana-2110/crowd-behaviour-analysis.git
    cd crowd-behaviour-analysis
    ```

2.  **Create and activate virtual environment:**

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

3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

## ⚙️ Configuration (Optional)

Set your Hugging Face token to avoid rate limits when downloading CLIP:

-   **Windows:** `$env:HF_TOKEN = "your_token_here"`
-   **Linux/Mac:** `export HF_TOKEN="your_token_here"`

## 💻 Usage

### Image Inference

```bash
python inference/image_infer.py "path/to/image.jpg"
```

Outputs detected behavior, confidence score, and person count. Saves an annotated image as `annotated_<filename>`.

### Video Inference

```bash
python inference/video_infer.py "path/to/video.mp4"
```

Processes **every frame** at the original FPS and saves a smooth annotated video as `output_<filename>.mp4` with:
- 🟢 Bounding boxes on each person with **behavior label + confidence**
- 📊 Top banner showing **current behavior** and **person count**

#### CLI Options

| Argument | Default | Description |
|----------|---------|-------------|
| `video_path` | *(required)* | Path to the input video |
| `--model` | `yolov8m.pt` | YOLO model to use |
| `--confidence` | `0.3` | YOLO detection confidence threshold (0.0–1.0) |
| `--clip-interval` | `1.0` | Seconds between CLIP behavior analysis |

**Example with all options:**
```bash
python inference/video_infer.py "test video/test.mp4" --model yolov8m.pt --confidence 0.4 --clip-interval 2
```

## 🔍 Supported Behaviors

| Behavior | Emoji |
|----------|-------|
| People walking normally | 🚶 |
| Crowd running in panic | 🏃 |
| People fighting in public | � |
| People standing and talking | 🗣️ |
| Queue formation | 🧍‍♂️ |
| Crowd dispersing suddenly | 💨 |

## 🧠 Technical Details

| Component | Model | Purpose |
|-----------|-------|---------|
| **CLIP** | `openai/clip-vit-base-patch32` | Zero-shot behavior classification via text–image matching |
| **YOLOv8** | `yolov8m.pt` (Medium) | Person detection and crowd density estimation |

**Pipeline:**
1. YOLO runs on **every frame** for person detection + bounding boxes
2. CLIP runs every **1 second** for behavior classification (label persists between analyses)
3. Both results are overlaid on each frame and written to the output video

**Optimizations:**
- GPU auto-detection with FP16 (half-precision) for ~2× speedup
- In-memory frame processing (no disk I/O for temp files)
- YOLOv8m provides 3-4× speed over YOLOv8x with minimal accuracy trade-off

## 🚧 Limitations & Future Work

-   **Accuracy**: Dependent on CLIP's general pre-trained knowledge
-   **Performance**: CPU inference is functional but slower; GPU recommended for large videos
-   **Future Improvements**:
    -   Fine-tune CLIP on crowd behavior datasets
    -   Add real-time webcam inference
    -   Implement a web UI dashboard

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.