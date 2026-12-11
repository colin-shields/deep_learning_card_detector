import cv2
import numpy as np
import keras

from train_classifier import CLASS_NAMES

model = keras.models.load_model("card_classifier_mobilenetv2.keras")

input_shape = model.input_shape  # Typically (None, height, width, 3)
img_height, img_width = input_shape[1], input_shape[2]


def classify(frame):
    """Classify a single card."""
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resized_frame = cv2.resize(rgb_frame, (img_width, img_height))

    img_array = np.expand_dims(resized_frame, axis=0)

    predictions = model.predict(img_array, verbose=0)
    score = predictions[0]

    predicted_class = CLASS_NAMES[np.argmax(score)]
    confidence = 100 * np.max(score)

    return predicted_class, confidence


if __name__ == '__main__':

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        exit()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to capture frame.")
            break

        predicted_class, confidence = classify(frame)

        # Overlay prediction.
        label = f"{predicted_class}: {confidence:.1f}%"
        cv2.putText(
            frame,
            label,
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
        )

        cv2.imshow("Card Classifier", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
