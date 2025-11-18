# Wildfire Detection Project

## Project Overview
This project implements a wildfire detection system using YOLOv8 (Ultralytics) for real-time detection of fire and smoke in videos and images. The system processes video inputs to identify fire and smoke occurrences, draws bounding boxes around detected objects, and outputs annotated videos or images. It also includes accuracy testing on image datasets.

## Features
- **Video Processing**: Detect fire and smoke in video files with bounding box annotations
- **Image Testing**: Evaluate model accuracy on test images with IoU calculations
- **Dual Detection**: Separate trackers for fire and smoke detection
- **Output Generation**: Save annotated videos and images
- **Model Flexibility**: Support for custom YOLOv8 models
- **Stub Caching**: Option to cache detections for faster reprocessing

## Installation
1. Clone this repository:
   ```bash
   git clone <repository-url>
   cd wildfire-detection
   ```

2. Install required dependencies:
   ```bash
   pip install ultralytics opencv-python torch numpy tqdm
   ```

## Usage

### Video Processing
Run the main script to process a video for fire and smoke detection:

```bash
python main.py
```

This will:
- Read the input video from `Input_video/input_video.mp4`
- Detect fire using `models/best.pt`
- Detect smoke using `models/smoke.pt`
- Draw bounding boxes on detected objects
- Save the output video to `output_video/output_videos1.avi`

For fire-only detection:
```bash
python main1.py
```

### Image Accuracy Testing
Test model accuracy on images:

```bash
python acc.py
```

This will:
- Process images from `test/images/`
- Compare detections with ground truth labels in `test/labels/`
- Save annotated images to `output/`
- Display detection results and save outputs

## Dataset Description
The project includes a fire dataset located in `fire_dataset/`:
- `fire_images/`: Images containing fire
- `non_fire_images/`: Images without fire

Test data is available in `test/` with corresponding labels for accuracy evaluation.

## Model Details
- **Fire Detection Model**: `models/best.pt` - YOLOv8 model trained for fire detection
- **Smoke Detection Model**: `models/smoke.pt` - YOLOv8 model trained for smoke detection
- **Confidence Threshold**: 0.16 (configurable in detection scripts)
- **Classes**: Fire (0), Smoke (1), Tree (2), Person (3)

## Project Structure
```
wildfire-detection/
├── main.py                 # Main script for video processing (fire + smoke)
├── main1.py                # Video processing script (fire only)
├── acc.py                  # Image accuracy testing script
├── detection/              # Detection module
│   ├── __init__.py
│   ├── fire_detection.py   # FireTracker class
│   └── smoke_detection.py  # SmokeTracker class
├── utils/                  # Utility functions
│   ├── __init__.py
│   └── video_utils.py      # Video reading/writing functions
├── models/                 # Pre-trained YOLO models
│   ├── best.pt
│   └── smoke.pt
├── fire_dataset/           # Training dataset
│   ├── fire_images/
│   └── non_fire_images/
├── Input_video/            # Input video files
│   └── input_video.mp4
├── output/                 # Output annotated images
├── output_video/           # Output annotated videos
├── test/                   # Test images and labels
│   ├── images/
│   └── labels/
├── tracker_stubs/          # Cached detection results
│   ├── fire_detection.pkl
│   └── smoke_detection.pkl
├── training/               # Training notebooks
│   ├── fire_detection.ipynb
│   └── fire_detection - Copy.ipynb
└── README.md
```

## Requirements
- Python 3.7+
- ultralytics (YOLOv8)
- opencv-python
- torch
- numpy
- tqdm
- pathlib

## Configuration
- Input video path: Modify `input_video_path` in `main.py` or `main1.py`
- Model paths: Update `model_path` in detection classes
- Confidence threshold: Adjust `conf` parameter in `detect_frame` methods
- Output paths: Change save locations in scripts as needed

## Training
Training notebooks are available in the `training/` directory for model training and fine-tuning.

## License
[Add license information if applicable]
