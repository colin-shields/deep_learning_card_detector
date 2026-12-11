"""
Test the full pipeline with OpenCV loop:
    capture frame -> detect card positions (YOLO) -> classify each card -> display

Requires trained classifier and detector, obtained from train_classifier.py and train_detector.py, respectively.
"""

import cv2

from classify import classify
from predict import predict, crop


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

        prediction = predict(frame)
        for _, conf, (x1, y1, x2, y2) in prediction:
            cropped = crop(frame, x1, y1, x2, y2)
            predicted_class, confidence = classify(cropped)
            label = f"{predicted_class}: {confidence:.2f}%"

            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                annotated_frame,
                label,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

        cv2.imshow("Card Detector/Classifier", annotated_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
