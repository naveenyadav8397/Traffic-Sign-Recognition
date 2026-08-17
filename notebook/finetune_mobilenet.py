import os
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras import layers

from preprocessing import train_ds, val_ds

# best MobileNet V2 model load

model = tf.keras.models.load_model(
    "models/best_mobilenetv2.keras"
)

print("MobileNetV2 model loaded!")

# Base Model Identify
base_model = None

for layer in model.layers:
    if isinstance(
        layer,
        tf.keras.Model
    ):
        base_model = layer
        break

print("Base model:", base_model.name)

base_model.trainable = True
base_model.trainable = False

for layer in base_model.layers[:-30]:
    layer.trainable = False

for layer in base_model.layers[-30:]:
    layer.trainable = True

trainable_count = sum(
    layer.trainable
    for layer in base_model.layers
)

print(
    "Trainable base layers:",
    trainable_count
)

# Model Recompile
model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=1e-5
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("Model recompiled for fine-tuning!")

# callbacks
os.makedirs("models", exist_ok=True)

checkpoint = tf.keras.callbacks.ModelCheckpoint(
    "models/best_mobilenetv2_finetuned.keras",
    monitor="val_accuracy",
    save_best_only=True,
    mode="max",
    verbose=1
)

early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=4,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=2,
    min_lr=1e-7,
    verbose=1
)

# fine tuning start
history_ft = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10,
    callbacks=[
        checkpoint,
        early_stopping,
        reduce_lr
    ]
)

# Best Fine-Tuned Model Load
best_model = tf.keras.models.load_model(
    "models/best_mobilenetv2_finetuned.keras"
)

print("Fine-tuned model loaded!")

# final validation result
val_loss, val_accuracy = best_model.evaluate(
    val_ds,
    verbose=1
)

print("Fine-tuned Validation Loss:", val_loss)
print("Fine-tuned Validation Accuracy:", val_accuracy)

# fine_tuning Accuracy Graph
plt.figure(figsize=(8, 5))

plt.plot(
    history_ft.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history_ft.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("MobileNetV2 Fine-Tuning Accuracy")
plt.legend()

plt.show()

# Loss Graph
plt.figure(figsize=(8, 5))

plt.plot(
    history_ft.history["loss"],
    label="Training Loss"
)

plt.plot(
    history_ft.history["val_loss"],
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("MobileNetV2 Fine-Tuning Loss")
plt.legend()

plt.show()