import os
import shutil
import random
import numpy as np
import matplotlib.pyplot as plt

import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.layers import Flatten, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# =====================================================
# CHANGE THIS PATH TO YOUR ORIGINAL DATASET
# =====================================================

SOURCE_DATASET = r"C:\Aakarshit\Final Project\archive\Eye_diseases"

# If your dataset contains another Eye_diseases folder,
# uncomment the following line:
#
# SOURCE_DATASET = r"C:\Aakarshit\Final Project\archive\Eye_diseases\Eye_diseases"

# =====================================================
# OUTPUT DIRECTORY
# =====================================================

BASE_DIR = "EyeDataset"

TRAIN_DIR = os.path.join(BASE_DIR, "train")
VAL_DIR = os.path.join(BASE_DIR, "validation")
TEST_DIR = os.path.join(BASE_DIR, "test")


# =====================================================
# CREATE TRAIN/VALIDATION/TEST IF NOT EXISTS
# =====================================================

if not os.path.exists(TRAIN_DIR):

    print("\nCreating train/validation/test folders...\n")

    os.makedirs(TRAIN_DIR, exist_ok=True)
    os.makedirs(VAL_DIR, exist_ok=True)
    os.makedirs(TEST_DIR, exist_ok=True)

    classes = [
        d for d in os.listdir(SOURCE_DATASET)
        if os.path.isdir(os.path.join(SOURCE_DATASET, d))
    ]

    print("Classes:", classes)

    for cls in classes:

        class_folder = os.path.join(SOURCE_DATASET, cls)

        images = [
            img for img in os.listdir(class_folder)
            if img.lower().endswith(
                (".jpg", ".jpeg", ".png", ".bmp", ".webp")
            )
        ]

        train_imgs, temp_imgs = train_test_split(
            images,
            test_size=0.2,
            random_state=42
        )

        val_imgs, test_imgs = train_test_split(
            temp_imgs,
            test_size=0.5,
            random_state=42
        )

        os.makedirs(os.path.join(TRAIN_DIR, cls), exist_ok=True)
        os.makedirs(os.path.join(VAL_DIR, cls), exist_ok=True)
        os.makedirs(os.path.join(TEST_DIR, cls), exist_ok=True)

        for img in train_imgs:
            shutil.copy(
                os.path.join(class_folder, img),
                os.path.join(TRAIN_DIR, cls, img)
            )

        for img in val_imgs:
            shutil.copy(
                os.path.join(class_folder, img),
                os.path.join(VAL_DIR, cls, img)
            )

        for img in test_imgs:
            shutil.copy(
                os.path.join(class_folder, img),
                os.path.join(TEST_DIR, cls, img)
            )

    print("\nDataset split completed!\n")

else:
    print("\nDataset already split.\n")


# =====================================================
# IMAGE GENERATORS
# =====================================================

train_gen = ImageDataGenerator(
    rescale=1/255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)

test_gen = ImageDataGenerator(
    rescale=1/255
)


# =====================================================
# LOAD DATA
# =====================================================

train_data = train_gen.flow_from_directory(
    TRAIN_DIR,
    target_size=(224,224),
    batch_size=32,
    class_mode="categorical"
)

validation_data = test_gen.flow_from_directory(
    VAL_DIR,
    target_size=(224,224),
    batch_size=32,
    class_mode="categorical"
)

test_data = test_gen.flow_from_directory(
    TEST_DIR,
    target_size=(224,224),
    batch_size=32,
    class_mode="categorical",
    shuffle=False
)

print("\nClass Labels:")
print(train_data.class_indices)


# =====================================================
# CNN MODEL
# =====================================================

model = Sequential()

model.add(
    Conv2D(
        32,
        (3,3),
        activation="relu",
        input_shape=(224,224,3)
    )
)

model.add(MaxPooling2D())

model.add(
    Conv2D(
        64,
        (3,3),
        activation="relu"
    )
)

model.add(MaxPooling2D())

model.add(
    Conv2D(
        128,
        (3,3),
        activation="relu"
    )
)

model.add(MaxPooling2D())

model.add(Flatten())

model.add(Dense(128, activation="relu"))

model.add(Dropout(0.5))

model.add(Dense(train_data.num_classes, activation="softmax"))


# =====================================================
# COMPILE
# =====================================================

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)


# =====================================================
# TRAIN
# =====================================================

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

history = model.fit(
    train_data,
    validation_data=validation_data,
    epochs=20,
    callbacks=[early_stop]
)


# =====================================================
# EVALUATE
# =====================================================

loss, accuracy = model.evaluate(test_data)

print("\nTest Accuracy:", accuracy)
print("Test Loss:", loss)


# =====================================================
# SAVE MODEL
# =====================================================

model.save("Eye_Disease_CNN.keras")

print("\nModel Saved Successfully!")


# =====================================================
# ACCURACY GRAPH
# =====================================================

plt.figure(figsize=(8,5))

plt.plot(history.history["accuracy"], label="Training")

plt.plot(history.history["val_accuracy"], label="Validation")

plt.title("Accuracy")

plt.xlabel("Epoch")

plt.ylabel("Accuracy")

plt.legend()

plt.savefig("accuracy.png")

plt.show()


# =====================================================
# LOSS GRAPH
# =====================================================

plt.figure(figsize=(8,5))

plt.plot(history.history["loss"], label="Training")

plt.plot(history.history["val_loss"], label="Validation")

plt.title("Loss")

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.legend()

plt.savefig("loss.png")

plt.show()


# =====================================================
# CLASSIFICATION REPORT
# =====================================================

predictions = model.predict(test_data)

predicted = np.argmax(predictions, axis=1)

print(
    classification_report(
        test_data.classes,
        predicted,
        target_names=list(train_data.class_indices.keys())
    )
)

print("Confusion Matrix:\n")

print(
    confusion_matrix(
        test_data.classes,
        predicted
    )
)