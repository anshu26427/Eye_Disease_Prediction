import os
import shutil
from sklearn.model_selection import train_test_split

# ==========================================================
# CHANGE THIS PATH TO YOUR DATASET FOLDER
# ==========================================================
# Example:
# dataset/
# ├── Bulging_Eyes/
# ├── Cataracts/
# ├── Crossed_Eyes/
# ├── Glaucoma/
# └── Uveitis/

SOURCE_DATASET = "dataset"

# ==========================================================

OUTPUT_FOLDER = "EyeDataset"

TRAIN_FOLDER = os.path.join(OUTPUT_FOLDER, "train")
VAL_FOLDER = os.path.join(OUTPUT_FOLDER, "validation")
TEST_FOLDER = os.path.join(OUTPUT_FOLDER, "test")

os.makedirs(TRAIN_FOLDER, exist_ok=True)
os.makedirs(VAL_FOLDER, exist_ok=True)
os.makedirs(TEST_FOLDER, exist_ok=True)

print("=" * 50)
print("Creating Train / Validation / Test Dataset")
print("=" * 50)

# Supported image formats
IMAGE_EXTENSIONS = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff"
)

# Find class folders
classes = [
    folder
    for folder in os.listdir(SOURCE_DATASET)
    if os.path.isdir(os.path.join(SOURCE_DATASET, folder))
]

print("\nClasses Found:")
print(classes)

for cls in classes:

    class_path = os.path.join(SOURCE_DATASET, cls)

    images = []

    for file in os.listdir(class_path):
        if file.lower().endswith(IMAGE_EXTENSIONS):
            images.append(file)

    print(f"\n{cls}")
    print(f"Images Found : {len(images)}")

    if len(images) == 0:
        print("No images found. Skipping...")
        continue

    # Create folders
    os.makedirs(os.path.join(TRAIN_FOLDER, cls), exist_ok=True)
    os.makedirs(os.path.join(VAL_FOLDER, cls), exist_ok=True)
    os.makedirs(os.path.join(TEST_FOLDER, cls), exist_ok=True)

    # If class has very few images
    if len(images) < 5:

        print("Very small dataset. Copying all images to train folder.")

        for img in images:
            shutil.copy(
                os.path.join(class_path, img),
                os.path.join(TRAIN_FOLDER, cls, img)
            )

        continue

    # 80% Train
    # 10% Validation
    # 10% Test

    train_imgs, temp_imgs = train_test_split(
        images,
        test_size=0.20,
        random_state=42,
        shuffle=True
    )

    val_imgs, test_imgs = train_test_split(
        temp_imgs,
        test_size=0.50,
        random_state=42,
        shuffle=True
    )

    # Copy Train
    for img in train_imgs:

        shutil.copy(
            os.path.join(class_path, img),
            os.path.join(TRAIN_FOLDER, cls, img)
        )

    # Copy Validation
    for img in val_imgs:

        shutil.copy(
            os.path.join(class_path, img),
            os.path.join(VAL_FOLDER, cls, img)
        )

    # Copy Test
    for img in test_imgs:

        shutil.copy(
            os.path.join(class_path, img),
            os.path.join(TEST_FOLDER, cls, img)
        )

    print(f"Train      : {len(train_imgs)}")
    print(f"Validation : {len(val_imgs)}")
    print(f"Test       : {len(test_imgs)}")

print("\n" + "=" * 50)
print("Dataset Split Completed Successfully!")
print("=" * 50)

# Display final summary

print("\nSummary\n")

for cls in classes:

    train_count = len(os.listdir(os.path.join(TRAIN_FOLDER, cls))) if os.path.exists(os.path.join(TRAIN_FOLDER, cls)) else 0

    val_count = len(os.listdir(os.path.join(VAL_FOLDER, cls))) if os.path.exists(os.path.join(VAL_FOLDER, cls)) else 0

    test_count = len(os.listdir(os.path.join(TEST_FOLDER, cls))) if os.path.exists(os.path.join(TEST_FOLDER, cls)) else 0

    print(f"{cls}")
    print(f"Train      : {train_count}")
    print(f"Validation : {val_count}")
    print(f"Test       : {test_count}")
    print("-" * 30)