"""
Train the YOLO card detection model.

Requires dataset in the following YOLO structure:
    yolo_detection/
     |- train/
     |   |- images/
     |   `- labels/
     |- test/
     |   |- images/
     |   `- labels/
     |- valid/
     |   |- images/
     |   `- labels/
     `- data.yaml
"""

from pathlib import Path
import torch
from ultralytics import YOLO

# Model Configuration.

ROOT = Path(__file__).parent

DATA = ROOT / "yolo_detection" / "data.yaml"

MODEL_NAME = "yolo11s.pt"

EPOCHS = 60
IMAGE_SIZE = 512

# Device Configuration.

if torch.cuda.is_available():
    DEVICE = 0
    BATCH_SIZE = 16
    print("Using GPU:", torch.cuda.get_device_name(0))
else:
    DEVICE = "cpu"
    BATCH_SIZE = 4
    print("Using CPU")


# Training.

def train():

    if not DATA.exists():
        raise FileNotFoundError(
            "Dataset configuration not found. "
            "Run prepare_dataset.py first."
        )

    model = YOLO(MODEL_NAME)

    results = model.train(
        data=str(DATA),

        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,

        device=DEVICE,
        workers=0,

        # Output
        project=str(ROOT / "models"),
        name="card_detector",
        exist_ok=True,

        # Training configuration
        patience=15,
        save=True,
        save_period=10,
        plots=True,

        # Reproducibility
        seed=42,
        deterministic=True,

        # Card-specific augmentation
        degrees=180,
        fliplr=0.5,
        flipud=0.5,

        # Other settings
        cache=False,
        verbose=True
    )

    print("\nTraining complete!")
    print("Best model:")
    print(ROOT / "models/card_detector/weights/best.pt")

    return results


if __name__ == "__main__":
    train()
