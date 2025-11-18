import torch
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
from ultralytics import YOLO

# Define paths
test_image_dir = Path("test/images")
test_label_dir = Path("test/labels")
output_dir = Path("output")
output_dir.mkdir(exist_ok=True)  # Create output folder if not exists

# Load YOLOv8 model
model_path = "models/best.pt"
model = YOLO(model_path)  # Removed weights_only=True

# Define class names manually (Modify based on your dataset)
class_names = {0: "Fire", 1: "Smoke", 2: "Tree", 3: "Person"}

# Function to calculate Intersection over Union (IoU)
def calculate_iou(gt_box, pred_box):
    x1_gt, y1_gt, x2_gt, y2_gt = gt_box
    x1_pred, y1_pred, x2_pred, y2_pred = pred_box

    w_overlap = max(0, min(x2_gt, x2_pred) - max(x1_gt, x1_pred))
    h_overlap = max(0, min(y2_gt, y2_pred) - max(y1_gt, y1_pred))
    area_overlap = w_overlap * h_overlap

    area_gt = (x2_gt - x1_gt) * (y2_gt - y1_gt)
    area_pred = (x2_pred - x1_pred) * (y2_pred - y1_pred)

    iou = area_overlap / (area_gt + area_pred - area_overlap) if (area_gt + area_pred - area_overlap) > 0 else 0
    return iou

# Function to process an image
def process_image(image_path, label_path):
    image = cv2.imread(str(image_path))
    height, width, _ = image.shape

    # Load ground truth labels
    gt_boxes = []
    if label_path.exists():
        with open(str(label_path), 'r') as f:
            labels = [line.strip().split() for line in f.readlines()]
            for label in labels:
                # Convert from YOLO format (x_center, y_center, width, height) to (x_min, y_min, x_max, y_max)
                class_id = int(label[0])
                x_center, y_center, w, h = map(float, label[1:])
                x_min = int((x_center - w / 2) * width)
                y_min = int((y_center - h / 2) * height)
                x_max = int((x_center + w / 2) * width)
                y_max = int((y_center + h / 2) * height)
                gt_boxes.append((x_min, y_min, x_max, y_max, class_id))

    # Perform object detection
    results = model(image)
    
    # Extract detected bounding boxes
    detected_objects = []  # List to store detected objects
    
    if len(results[0].boxes) > 0:
        pred_boxes = results[0].boxes.xyxy.cpu().numpy()  # (xmin, ymin, xmax, ymax)
        confidences = results[0].boxes.conf.cpu().numpy()  # Confidence scores
        classes = results[0].boxes.cls.cpu().numpy().astype(int)  # Class IDs

        # Store results in dictionary format
        for i in range(len(pred_boxes)):
            class_id = classes[i]
            class_name = class_names.get(class_id, "Unknown")  # Convert class ID to name
            
            detected_objects.append({
                "class": class_name,
                "confidence": confidences[i],
                "bbox": pred_boxes[i].tolist()
            })
    else:
        pred_boxes = []
        confidences = []
        classes = []

    # Print detection results
    print(f"\nImage: {image_path.name}")
    if len(detected_objects) == 0:
        print("  No objects detected.")
    else:
        print("  Detected Objects:")
        for obj in detected_objects:
            print(f"    Class: {obj['class']}, Confidence: {obj['confidence']:.4f}, Bounding Box: {obj['bbox']}")

    # Draw bounding boxes on image
    for obj in detected_objects:
        x_min, y_min, x_max, y_max = map(int, obj["bbox"])
        confidence = obj["confidence"]
        class_name = obj["class"]

        # Draw rectangle around detected object
        cv2.rectangle(image, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
        
        # Label with class and confidence
        label = f"{class_name}: {confidence:.2f}"
        cv2.putText(image, label, (x_min, y_min - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # Save output image
    output_path = output_dir / image_path.name
    cv2.imwrite(str(output_path), image)
    print(f"  Output saved to {output_path}")

# Process all images in test folder
for image_path in test_image_dir.glob("*.jpg"):  # Adjust if using PNG or other formats
    label_path = test_label_dir / (image_path.stem + ".txt")
    process_image(image_path, label_path)
