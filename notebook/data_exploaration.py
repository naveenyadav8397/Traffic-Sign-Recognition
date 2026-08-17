import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

DATA_DIR = "data\GTSRB"
TRAIN_DIR = os.path.join(DATA_DIR, "Train")
TEST_DIR = os.path.join(DATA_DIR, "Test")
META_DIR = os.path.join(DATA_DIR, "Meta")


classes = sorted(
    [
        folder for folder in os.listdir(TRAIN_DIR)
        if os.path.isdir(os.path.join(TRAIN_DIR, folder))
    ]
)
print("Number of classes", len(classes))
print("Classes:", classes)

# total Training Images
class_counts = {}
for class_id in classes:
    class_path = os.path.join(TRAIN_DIR, class_id)

    images = [
        file for file in os.listdir(class_path)
        if file.lower().endswith((".png", ".jpg", ".jpeg"))
    ]
    class_counts[int(class_id)] = len(images)

total_train_images = sum(class_counts.values())
print("Total training images:", total_train_images)

# Class Distribution Table
count_df = pd.DataFrame(
    list(class_counts.items()),
    columns=["Class", "Images"]
)
count_df = count_df.sort_values("Class")
print(count_df.to_string(index=False))

# Class Distribution Graph
# plt.figure(figsize=(16, 6))
# sns.barplot(
#     data=count_df,
#     x="Class",
#     y="Images"
# )
# plt.title("GTSRB Traffic Sign Class Distribution")
# plt.xlabel("Traffic Sign Class")
# plt.ylabel("Number of Images")
# plt.show()

# Maximum and Minimum Class
max_class = count_df.loc[count_df["Images"].idxmax()]
min_class = count_df.loc[count_df["Images"].idxmin()]

print(
    "Maximum images:",
    int(max_class["Images"]),
    "→ Class",
    int(max_class["Class"])
)

print(
    "Minimum images:",
    int(min_class["Images"]),
    "→ Class",
    int(min_class["Class"])
)

## Image Load
class_id = "14"
class_path = os.path.join(TRAIN_DIR, class_id)
image_files = [
    file for file in os.listdir(class_path)
    if file.lower().endswith((".png", ".jpg", ".jpeg"))
]

image_path = os.path.join(class_path, image_files[0])

image = Image.open(image_path)

print("Image path:", image_path)
print("Image size:", image.size)
print("Image mode:", image.mode)

# Image Display
# plt.figure(figsize=(5, 5))
# plt.imshow(image)
# plt.title(f"Traffic Sign - Class {class_id}")
# plt.axis("off")
# plt.show()

# Different Class Image
# selected_classes = [0, 1, 2, 14, 33, 42]
# plt.figure(figsize=(12, 8))
# for i, class_id in enumerate(selected_classes):

#     class_path = os.path.join(
#         TRAIN_DIR,
#         str(class_id)
#     )

#     image_files = [
#         file for file in os.listdir(class_path)
#         if file.lower().endswith((".png", ".jpg", ".jpeg"))
#     ]

#     image_path = os.path.join(
#         class_path,
#         image_files[0]
#     )

#     image = Image.open(image_path)

#     plt.subplot(2, 3, i + 1)
#     plt.imshow(image)
#     plt.title(f"Class {class_id}")
#     plt.axis("off")

# plt.tight_layout()
# plt.show()

# Image Dimension Analysis
image_sizes = []
for class_id in classes:

    class_path = os.path.join(
        TRAIN_DIR,
        class_id
    )

    image_files = [
        file for file in os.listdir(class_path)
        if file.lower().endswith((".png", ".jpg", ".jpeg"))
    ]

    # Har class se first 10 images
    for file in image_files[:10]:

        image_path = os.path.join(
            class_path,
            file
        )

        image = Image.open(image_path)

        image_sizes.append(image.size)

unique_sizes = set(image_sizes)

print("Images checked:", len(image_sizes))
print("Unique image sizes:", len(unique_sizes))
print("Some image sizes:", list(unique_sizes)[:10])

# RGB check
print("Image mode:", image.mode)

if image.mode == "RGB":
    print("Image is RGB.")
else:
    print("Image is not RGB.")

# Image Array Check
image_array = np.array(image)

print("Array shape:", image_array.shape)
print("Data type:", image_array.dtype)
print("Minimum pixel value:", image_array.min())
print("Maximum pixel value:", image_array.max())

# Data Summary
print("=" * 50)
print("       GTSRB DATASET SUMMARY")
print("=" * 50)

print("Number of classes:", len(classes))
print("Training images:", total_train_images)
print("Test directory exists:", os.path.exists(TEST_DIR))
print("Meta directory exists:", os.path.exists(META_DIR))
print("=" * 50)