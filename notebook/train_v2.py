import os
import tensorflow as tf
import matplotlib.pyplot as plt

from preprocessing import train_ds, val_ds
from cnn_model_v2 import model


print("Datasets loaded!")
print("Improved CNN loaded!")

model.summary()


os.makedirs("../models", exist_ok=True)


checkpoint = tf.keras.callbacks.ModelCheckpoint(
    "models/best_traffic_sign_cnn_v2.keras",
    monitor="val_accuracy",
    save_best_only=True,
    mode="max",
    verbose=1
)


early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True,
    verbose=1
)


reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=2,
    min_lr=1e-6,
    verbose=1
)


history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=30,
    callbacks=[
        checkpoint,
        early_stopping,
        reduce_lr
    ]
)

# accuracy Graph
plt.figure(figsize=(8, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Improved CNN Accuracy")
plt.legend()

plt.show()

# Loss Graph
plt.figure(figsize=(8, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Improved CNN Loss")
plt.legend()

plt.show()

# Evaluate V2
best_model = tf.keras.models.load_model(
    "models/best_traffic_sign_cnn_v2.keras"
)

val_loss, val_accuracy = best_model.evaluate(
    val_ds,
    verbose=1
)

print("V2 Validation Loss:", val_loss)
print("V2 Validation Accuracy:", val_accuracy)