"""
Train the Keras card classifier model.

Requires dataset in the following structure:
    classification/
     |- StandardFront/
     |   |- image
     |   `- ...
     |- StandardBack/
     |   |- image
     |   `- ...
     |- UnoFront/
     |   |- image
     |   `- ...
     `- UnoBack/
         |- image
         `- ...

In the report, this dataset was obtained by manually sorting into classes the output of extract_crops.py on the
    yolo_detection dataset.
"""

import os
import matplotlib.pyplot as plt
import tensorflow as tf

import keras
from keras import layers

CLASS_NAMES = ["UnoFront", "UnoBack", "StandardFront", "StandardBack"]
MODEL_PATH = "card_classifier_mobilenetv2.keras"


if __name__ == '__main__':
    SEED = 123
    BATCH_SIZE = 32
    IMG_SIZE = (160, 160)
    INPUT_DIR = "classification_combined"

    keras.utils.set_random_seed(SEED)

    EXPECTED_CLASSES = set(CLASS_NAMES)

    DATA_DIR = None
    for current_root, dirs, _ in os.walk(INPUT_DIR):
        if EXPECTED_CLASSES.issubset(set(dirs)):
            DATA_DIR = current_root
            break

    if DATA_DIR is None:
        raise FileNotFoundError("Could not find valid dataset")

    print("Dataset directory:", DATA_DIR)
    print("Class folders:", os.listdir(DATA_DIR))

    train_ds = keras.utils.image_dataset_from_directory(
        DATA_DIR,
        labels="inferred",
        label_mode="int",
        class_names=CLASS_NAMES,
        validation_split=0.20,
        subset="training",
        seed=SEED,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    # Load the validation portion without batching so it can be split by image.
    validation_all = keras.utils.image_dataset_from_directory(
        DATA_DIR,
        labels="inferred",
        label_mode="int",
        class_names=CLASS_NAMES,
        validation_split=0.20,
        subset="validation",
        seed=SEED,
        image_size=IMG_SIZE,
        batch_size=None,
        shuffle=True
    )

    num_validation_images = len(validation_all.file_paths)
    num_test_images = max(1, int(round(num_validation_images * 0.20)))
    num_val_images = num_validation_images - num_test_images

    val_ds = validation_all.take(num_val_images).batch(BATCH_SIZE)
    test_ds = validation_all.skip(num_val_images).batch(BATCH_SIZE)

    print("Class names:", train_ds.class_names)
    print("Training images:", len(train_ds.file_paths))
    print("Validation images:", num_val_images)
    print("Testing images:", num_test_images)

    AUTOTUNE = tf.data.AUTOTUNE

    train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)
    test_ds = test_ds.prefetch(buffer_size=AUTOTUNE)

    plt.figure(figsize=(10, 8))
    for images, labels in train_ds.take(1):
        for i in range(min(8, len(images))):
            ax = plt.subplot(2, 4, i + 1)
            plt.imshow(images[i].numpy().astype("uint8"))
            plt.title(CLASS_NAMES[int(labels[i])])
            plt.axis("off")
    plt.tight_layout()
    plt.show()

    data_augmentation = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.10),
    ])

    mobilenet_preprocess = layers.Rescaling(1.0 / 127.5, offset=-1)

    base_model = keras.applications.MobileNetV2(
        input_shape=IMG_SIZE + (3,),
        include_top=False,
        weights="imagenet"
    )

    base_model.trainable = False

    inputs = keras.Input(shape=IMG_SIZE + (3,))
    x = data_augmentation(inputs)
    x = mobilenet_preprocess(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.20)(x)
    outputs = layers.Dense(len(CLASS_NAMES), activation="softmax")(x)

    model = keras.Model(inputs, outputs)

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.summary()

    history_5 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=5
    )

    history_10 = model.fit(
        train_ds,
        validation_data=val_ds,
        initial_epoch=5,
        epochs=10
    )

    # Combine the two training-history objects for plotting.
    history = {}
    for metric in history_5.history:
        history[metric] = history_5.history[metric] + history_10.history[metric]

    print("\nResults after 5 epochs:")
    print("Training accuracy:   {:.4f}".format(history["accuracy"][4]))
    print("Validation accuracy: {:.4f}".format(history["val_accuracy"][4]))

    print("\nResults after 10 epochs:")
    print("Training accuracy:   {:.4f}".format(history["accuracy"][9]))
    print("Validation accuracy: {:.4f}".format(history["val_accuracy"][9]))

    epochs_range = range(1, len(history["accuracy"]) + 1)

    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, history["accuracy"], label="Training Accuracy")
    plt.plot(epochs_range, history["val_accuracy"], label="Validation Accuracy")
    plt.axvline(5, linestyle="--", alpha=0.5, label="Epoch 5")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, history["loss"], label="Training Loss")
    plt.plot(epochs_range, history["val_loss"], label="Validation Loss")
    plt.axvline(5, linestyle="--", alpha=0.5, label="Epoch 5")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()

    plt.tight_layout()
    plt.show()

    test_loss, test_accuracy = model.evaluate(test_ds, verbose=1)
    print("Test loss:     {:.4f}".format(test_loss))
    print("Test accuracy: {:.2%}".format(test_accuracy))

    model.save(MODEL_PATH)
    print("Model saved to:", MODEL_PATH)
