import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    classification_report
)

from preprocessing import val_ds


MODEL_PATH = "models/best_traffic_sign_cnn_v2.keras"

model = tf.keras.models.load_model(MODEL_PATH)

print("Improved CNN loaded successfully!")

# Validation Accuracy
val_loss, val_accuracy = model.evaluate(
    val_ds,
    verbose=1
)

print("\nV2 Validation Loss:", val_loss)
print("V2 Validation Accuracy:", val_accuracy)

# Prediction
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
print("Total predictions:", len(y_pred))

# Classification Report
print(
    classification_report(
        y_true,
        y_pred,
        digits=4
    )
)

# Confusion Matrix
cm = confusion_matrix(
    y_true,
    y_pred
)

print("Confusion matrix shape:", cm.shape)

plt.figure(figsize=(16, 14))

sns.heatmap(
    cm,
    annot=False,
    cmap="Blues",
    fmt="d"
)

plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.title("Improved CNN - Confusion Matrix")

plt.show()

# Per-Class Accuracy
class_accuracy = (
    cm.diagonal() /
    cm.sum(axis=1)
)

print("Per-class accuracy:\n")

for class_id, accuracy in enumerate(class_accuracy):

    print(
        f"Class {class_id}: "
        f"{accuracy * 100:.2f}%"
    )

# Most Confused Class
cm_no_diag = cm.copy()

np.fill_diagonal(
    cm_no_diag,
    0
)

confused_pairs = np.argwhere(
    cm_no_diag > 0
)

confused_pairs = sorted(
    confused_pairs,
    key=lambda x: cm_no_diag[x[0], x[1]],
    reverse=True
)

print("Top 10 confused class pairs:\n")

for actual, predicted in confused_pairs[:10]:

    print(
        f"Actual {actual} → "
        f"Predicted {predicted}: "
        f"{cm[actual, predicted]} images"
    )

# V1 vs V2 Accuracy Comparison
v1_accuracy = 0.0
v2_accuracy = val_accuracy

print("Basic CNN Accuracy:", v1_accuracy)
print("Improved CNN Accuracy:", v2_accuracy)

improvement = (
    v2_accuracy - v1_accuracy
) * 100

print(
    f"Improvement: {improvement:.2f} percentage points"
)