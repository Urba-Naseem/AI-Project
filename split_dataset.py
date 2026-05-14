import os
import shutil
import random

# Paths
SOURCE_DIR = "dataset_raw"
DEST_DIR = "dataset"

TRAIN_SPLIT = 0.7
VAL_SPLIT = 0.2
TEST_SPLIT = 0.1

# Create folders
for split in ["train", "validation", "test"]:
    os.makedirs(os.path.join(DEST_DIR, split), exist_ok=True)

# Loop through each class folder
for class_name in os.listdir(SOURCE_DIR):
    class_path = os.path.join(SOURCE_DIR, class_name)

    if not os.path.isdir(class_path):
        continue

    images = os.listdir(class_path)
    random.shuffle(images)

    total = len(images)
    train_end = int(TRAIN_SPLIT * total)
    val_end = int((TRAIN_SPLIT + VAL_SPLIT) * total)

    train_imgs = images[:train_end]
    val_imgs = images[train_end:val_end]
    test_imgs = images[val_end:]

    # Create class folders
    for split in ["train", "validation", "test"]:
        os.makedirs(os.path.join(DEST_DIR, split, class_name), exist_ok=True)

    # Copy files
    for img in train_imgs:
        shutil.copy(os.path.join(class_path, img),
                    os.path.join(DEST_DIR, "train", class_name, img))

    for img in val_imgs:
        shutil.copy(os.path.join(class_path, img),
                    os.path.join(DEST_DIR, "validation", class_name, img))

    for img in test_imgs:
        shutil.copy(os.path.join(class_path, img),
                    os.path.join(DEST_DIR, "test", class_name, img))

    print(f"{class_name} done!")

print("✅ Dataset split completed!")