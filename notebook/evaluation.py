import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    classification_report
)

# Load Best Model
MODEL_PATH = "models/best_traffic_sign_cnn.keras"
model = tf.keras.models.load_model(MODEL_PATH)
print("Best model loaded successfully!")

from preprocessing import val_ds
val_loss, val_accuracy = model.evaluate(
    val_ds,
    verbose=1
)

print("\nValidation Loss:", val_loss)
print("Validation Accuracy:", val_accuracy)

# Prediction Generate
y_true = []
y_pred = []

for images, labels in val_ds:

    predictions = model.predict(
        images,
        verbose=0
    )

    predicted_classes = np.argmax(
        predictions,
        axis=1
    )

    y_true.extend(labels.numpy())
    y_pred.extend(predicted_classes)

y_true = np.array(y_true)
y_pred = np.array(y_pred)

print("Predictions generated!")
print("True labels:", len(y_true))
print("Predicted labels:", len(y_pred))

# Classification report
report = classification_report(
    y_true,
    y_pred,
    digits=4
)

print(report)

# Confusion Matrix
cm = confusion_matrix(
    y_true,
    y_pred
)
print("Confusion Matrix Shape:", cm.shape)


# CM Visualisation
plt.figure(figsize=(16, 14))

sns.heatmap(
    cm,
    annot=False,
    cmap="Blues",
    fmt="d"
)

plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.title("Traffic Sign Confusion Matrix")

plt.show()

# Per Class Accuracy
class_accuracy = cm.diagonal() / cm.sum(axis=1)

for class_id, accuracy in enumerate(class_accuracy):

    print(
        f"Class {class_id}: "
        f"{accuracy * 100:.2f}%"
    )


# Most Confused Class
cm_without_diagonal = cm.copy()

np.fill_diagonal(
    cm_without_diagonal,
    0
)

confused_pairs = np.argwhere(
    cm_without_diagonal > 0
)

confused_pairs = sorted(
    confused_pairs,
    key=lambda x: cm_without_diagonal[x[0], x[1]],
    reverse=True
)

print("Most confused class pairs:\n")

for actual, predicted in confused_pairs[:10]:

    print(
        f"Actual {actual} → Predicted {predicted}: "
        f"{cm[actual, predicted]} images"
    )

# Wrong Prediction Count
wrong_predictions = np.sum(
    y_true != y_pred
)

total_predictions = len(y_true)

print("Total predictions:", total_predictions)
print("Wrong predictions:", wrong_predictions)
print(
    "Correct predictions:",
    total_predictions - wrong_predictions
)

# Manual Accuracy
manual_accuracy = (
    (total_predictions - wrong_predictions)
    / total_predictions
)

print(
    "Manual Accuracy:",
    manual_accuracy * 100,
    "%"
)

# Wrong Prediction Visualization
wrong_indices = np.where(
    y_true != y_pred
)[0]

print(
    "Number of wrong predictions:",
    len(wrong_indices)
)

images_to_show = []

for images, labels in val_ds:

    for image in images:
        images_to_show.append(
            image.numpy()
        )

images_to_show = np.array(images_to_show)

plt.figure(figsize=(12, 10))

for i, idx in enumerate(wrong_indices[:9]):

    plt.subplot(3, 3, i + 1)

    plt.imshow(
        images_to_show[idx]
    )

    plt.title(
        f"Actual: {y_true[idx]} | "
        f"Predicted: {y_pred[idx]}"
    )

    plt.axis("off")

plt.tight_layout()
plt.show()