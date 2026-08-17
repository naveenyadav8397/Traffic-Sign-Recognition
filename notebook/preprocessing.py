import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.model_selection import train_test_split

DATA_DIR = "data\GTSRB"
TRAIN_DIR = os.path.join(DATA_DIR, "Train")

# Class
classes = sorted(
    [
        folder for folder in os.listdir(TRAIN_DIR)
        if os.path.isdir(os.path.join(TRAIN_DIR, folder))
    ],
    key=int
)
class_names = [int(x) for x in classes]

print("Number of classes:", len(class_names))
print("Classes:", class_names)

# Create Images and labels
image_paths = []
labels = []

for class_id in classes:

    class_path = os.path.join(TRAIN_DIR, class_id)
    for image_name in os.listdir(class_path):
        if image_name.lower().endswith(
            (".png", ".jpg", ".jpeg")
        ):
            image_paths.append(
                os.path.join(class_path, image_name)
            )
            labels.append(int(class_id))

print("Total images:", len(image_paths))
print("Total labels:", len(labels))

# Train/Validation Split
X_train, X_val, y_train, y_val = train_test_split(
    image_paths,
    labels,
    test_size=0.20,
    random_state=42,
    stratify=labels
)

print("Training images:", len(X_train))
print("Validation images:", len(X_val))

# Image Loading Function
IMG_SIZE = (64, 64)

def load_image(image_path, label):
    image = tf.io.read_file(image_path)

    image = tf.image.decode_image(
        image,
        channels=3,
        expand_animations=False
    )
    image = tf.image.resize(
        image,
        IMG_SIZE
    )
    image = tf.cast(image, tf.float32) / 255.0
    return image, label

# Test Function
sample_image, sample_label = load_image(
    X_train[0],
    y_train[0]
)

print("Image shape:", sample_image.shape)
print("Label:", sample_label)
print("Minimum pixel:", tf.reduce_min(sample_image).numpy())
print("Maximum pixel:", tf.reduce_max(sample_image).numpy())

# Processed Image
plt.figure(figsize=(5, 5))
plt.imshow(sample_image)
plt.title(f"Class: {sample_label}")
plt.axis("off")

plt.show()

# Tensorflow Dataset
BATCH_SIZE = 32

train_ds = tf.data.Dataset.from_tensor_slices(
    (X_train, y_train)
)
val_ds = tf.data.Dataset.from_tensor_slices(
    (X_val, y_val)
)

# Map Preprocessing
train_ds = train_ds.map(
    load_image,
    num_parallel_calls=tf.data.AUTOTUNE
)
val_ds = val_ds.map(
    load_image,
    num_parallel_calls=tf.data.AUTOTUNE
)


# Shuffle, Batch, Prefetch
train_ds = (
    train_ds
    .shuffle(1000)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)
val_ds = (
    val_ds
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)

# Check Batch
images, labels_batch = next(iter(train_ds))

print("Batch image shape:", images.shape)
print("Batch labels shape:", labels_batch.shape) 

# Data Augmentation
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomRotation(0.08),
    tf.keras.layers.RandomZoom(0.10),
    tf.keras.layers.RandomTranslation(
        height_factor=0.10,
        width_factor=0.10
    ),
    tf.keras.layers.RandomContrast(0.10)
])

# Augmentation Visualize
plt.figure(figsize=(12, 8))

for i in range(6):

    augmented_image = data_augmentation(
        images[i:i+1],
        training=True
    )[0]

    plt.subplot(2, 3, i + 1)
    plt.imshow(augmented_image)
    plt.title(f"Class {labels_batch[i].numpy()}")
    plt.axis("off")

plt.tight_layout()
plt.show()