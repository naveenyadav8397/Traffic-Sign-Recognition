import os
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

DATA_DIR = "data/GTSRB"
TEST_DIR = os.path.join(DATA_DIR, "Test")

# Test image check
test_images = []

for root, dirs, files in os.walk(TEST_DIR):

    for file in files:

        if file.lower().endswith(
            (".png", ".jpg", ".jpeg")
        ):

            test_images.append(
                os.path.join(root, file)
            )

print("Total test images:", len(test_images))

# Test.csv Load
TEST_CSV = os.path.join(
    DATA_DIR,
    "Test.csv"
)

test_df = pd.read_csv(TEST_CSV)

print(test_df.head())
print("Test CSV shape:", test_df.shape)
print(test_df.columns.tolist())

test_paths = test_df["Path"].values
test_labels = test_df["ClassId"].values

print("Test paths:", len(test_paths))
print("Test labels:", len(test_labels))

test_paths = [
    os.path.join(DATA_DIR, path)
    for path in test_paths
]

# Test Image Preprocessing
IMG_SIZE = (64, 64)

def load_test_image(path, label):

    image = tf.io.read_file(path)

    image = tf.image.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image = tf.image.resize(
        image,
        IMG_SIZE
    )

    image = tf.cast(
        image,
        tf.float32
    ) / 255.0

    return image, label

# Test Dataset Create
test_ds = tf.data.Dataset.from_tensor_slices(
    (test_paths, test_labels)
)

test_ds = test_ds.map(
    load_test_image,
    num_parallel_calls=tf.data.AUTOTUNE
)

test_ds = test_ds.batch(32).prefetch(
    tf.data.AUTOTUNE
)

print("Test dataset created successfully!")

# Best Model Load
MODEL_PATH = "models/best_traffic_sign_cnn_v2.keras"
model = tf.keras.models.load_model(
    MODEL_PATH
)

print("Best model loaded!")

# Final Test evaluation

test_loss, test_accuracy = model.evaluate(
    test_ds,
    verbose=1
)

print("FINAL TEST RESULTS")

print(
    "Test Loss:",
    test_loss
)

print(
    "Test Accuracy:",
    test_accuracy
)

print(
    "Test Accuracy (%):",
    test_accuracy * 100
)

# Test Prediction
y_true = []
y_pred = []

for images, labels in test_ds:

    predictions = model.predict(
        images,
        verbose=0
    )

    predicted_classes = np.argmax(
        predictions,
        axis=1
    )

    y_true.extend(
        labels.numpy()
    )

    y_pred.extend(
        predicted_classes
    )

y_true = np.array(y_true)
y_pred = np.array(y_pred)

print(
    "Predictions generated:",
    len(y_pred)
)

# Classification report
print(
    classification_report(
        y_true,
        y_pred,
        digits=4
    )
)

# Test confusion matrix
cm = confusion_matrix(
    y_true,
    y_pred
)

print(
    "Confusion Matrix Shape:",
    cm.shape
)

# Visualize
plt.figure(figsize=(16, 14))

sns.heatmap(
    cm,
    annot=False,
    cmap="Blues",
    fmt="d"
)

plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.title("Final Test Confusion Matrix")

plt.show()

# Save final result
os.makedirs(
    "../outputs",
    exist_ok=True
)

final_results = pd.DataFrame({
    "Metric": [
        "Test Loss",
        "Test Accuracy"
    ],
    "Value": [
        test_loss,
        test_accuracy
    ]
})

final_results.to_csv(
    "outputs/final_test_results.csv",
    index=False
)

print(
    "Final test results saved!"
)
