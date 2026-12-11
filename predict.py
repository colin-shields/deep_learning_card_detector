import cv2
from ultralytics import YOLO
from pathlib import Path
# import os


ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "models" / "card_detector" / "weights" / "best.pt"

model = YOLO(MODEL_PATH)


def predict(frame):
    """
    Predict the location of cards within an image.
    :return: tuple representation of bounding box as (class, confidence, (x1, y1, x2, y2))
    """
    results = model(frame, stream=True, verbose=False)
    boxes = []
    for result in results:
        for box in result.boxes:
            boxes.append((
                int(box.cls[0]),
                float(box.conf[0]),
                tuple(map(int, box.xyxy[0]))
            ))
    return boxes


def crop(frame, x1, y1, x2, y2):
    """Given bounding box corners, return the cropped region within the bounding box."""
    return frame[y1:y2, x1:x2]


if __name__ == '__main__':

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        exit()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to grab frame.")
            break

        annotated_frame = frame.copy()

        pred = predict(frame)
        for label, conf, (x1, y1, x2, y2) in pred:
            # Overlay each bounding box in green, with its class and confidence above.
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                annotated_frame,
                f"{label} {conf:.2f}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

        cv2.imshow("YOLO Card Detector", annotated_frame)

        key = cv2.waitKey(1) & 0xFF

        # Exit with 'q'.
        if key == ord("q"):
            break

        # Test for main pipeline.
        # # Save the cropped images with 'm'.
        # elif key == ord("m"):
        #     os.makedirs("detector_test_out", exist_ok=True)
        #     for label, conf, (x1, y1, x2, y2) in pred:
        #         cropped = crop(frame, x1, y1, x2, y2)
        #         cv2.imwrite(f"detector_out/{conf:.3f}.png", cropped)

    cap.release()
    cv2.destroyAllWindows()
