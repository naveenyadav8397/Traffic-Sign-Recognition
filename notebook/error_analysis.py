import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os

from sklearn.metrics import confusion_matrix

from preprocessing import val_ds


MODEL_PATH = "models/best_mobilenetv2_finetuned.keras"

model = tf.keras.models.load_model(MODEL_PATH)

# Prediction Generate
y_true = []
y_pred = []
all_images = []

for images, labels in val_ds:

    predictions = model.predict(
        images,
        verbose=0
    )

    predicted_classes = np.argmax(
        predictions,
        axis=1
    )

    all_images.extend(images.numpy())
    y_true.extend(labels.numpy())
    y_pred.extend(predicted_classes)

y_true = np.array(y_true)
y_pred = np.array(y_pred)
all_images = np.array(all_images)

print("Total images:", len(all_images))

# Find wrong prediction
wrong_indices = np.where(
    y_true != y_pred
)[0]

print("Total wrong predictions:", len(wrong_indices))

accuracy = np.mean(y_true == y_pred)

print(
    f"Accuracy: {accuracy * 100:.2f}%"
)

# wrong prediction visualize
plt.figure(figsize=(12, 10))

for i, idx in enumerate(wrong_indices[:12]):

    plt.subplot(3, 4, i + 1)

    plt.imshow(all_images[idx])

    plt.title(
        f"Actual: {y_true[idx]}\n"
        f"Predicted: {y_pred[idx]}"
    )

    plt.axis("off")

plt.tight_layout()
plt.show()

# Most confused pair
cm = confusion_matrix(
    y_true,
    y_pred
)

cm_no_diag = cm.copy()

np.fill_diagonal(
    cm_no_diag,
    0
)

pairs = np.argwhere(
    cm_no_diag > 0
)

pairs = sorted(
    pairs,
    key=lambda x: cm_no_diag[x[0], x[1]],
    reverse=True
)

print("Top 15 confused pairs:\n")

for actual, predicted in pairs[:15]:

    count = cm[actual, predicted]

    print(
        f"Actual {actual} → "
        f"Predicted {predicted}: "
        f"{count} images"
    )

# Per-Class accuracy
class_accuracy = (
    cm.diagonal() /
    cm.sum(axis=1)
)

for class_id, acc in enumerate(class_accuracy):

    print(
        f"Class {class_id}: "
        f"{acc * 100:.2f}%"
    )

# Weak classes
weak_classes = np.argsort(
    class_accuracy
)[:10]

print("\n10 weakest classes:")

for class_id in weak_classes:

    print(
        f"Class {class_id}: "
        f"{class_accuracy[class_id] * 100:.2f}%"
    )

# Most confused visualize
actual_class = pairs[0][0]
predicted_class = pairs[0][1]

print(
    "Most confused:",
    actual_class,
    "→",
    predicted_class
)

indices = np.where(
    (y_true == actual_class) &
    (y_pred == predicted_class)
)[0]

plt.figure(figsize=(12, 8))

for i, idx in enumerate(indices[:8]):

    plt.subplot(2, 4, i + 1)

    plt.imshow(all_images[idx])

    plt.title(
        f"{actual_class} → {predicted_class}"
    )

    plt.axis("off")

plt.tight_layout()
plt.show()

# Confidence analysis
all_probabilities = []

for images, labels in val_ds:

    probabilities = model.predict(
        images,
        verbose=0
    )

    all_probabilities.extend(
        probabilities
    )

all_probabilities = np.array(
    all_probabilities
)

confidence = np.max(
    all_probabilities,
    axis=1
)

wrong_confidence = confidence[
    y_true != y_pred
]

print(
    "Average confidence on wrong predictions:",
    wrong_confidence.mean()
)

# Save error analysis

os.makedirs("../outputs", exist_ok=True)

error_df = pd.DataFrame({
    "Actual": y_true,
    "Predicted": y_pred,
    "Confidence": confidence,
    "Correct": y_true == y_pred
})

error_df.to_csv(
    "outputs/error_analysis.csv",
    index=False
)

print("Error analysis saved!")