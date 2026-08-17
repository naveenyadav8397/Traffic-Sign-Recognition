import tensorflow as tf
import pandas as pd
import os

from preprocessing import val_ds

# All trained Model Load
models = {
    "Basic CNN": "models/best_traffic_sign_cnn.keras",
    "Improved CNN": "models/best_traffic_sign_cnn_v2.keras",
    "MobileNetV2": "models/best_mobilenetv2.keras",
    "Fine-Tuned MobileNetV2": "models/best_mobilenetv2_finetuned.keras"
}

# Evaluate
results = []

for model_name, model_path in models.items():

    print(f"\nEvaluating: {model_name}")

    model = tf.keras.models.load_model(model_path)

    loss, accuracy = model.evaluate(
        val_ds,
        verbose=0
    )

    results.append({
        "Model": model_name,
        "Validation Loss": loss,
        "Validation Accuracy": accuracy
    })

    print(
        f"Accuracy: {accuracy:.4f}"
    )

# Comparison Table
results_df = pd.DataFrame(results)

print("\nModel Comparison:")
print(results_df)


results_df["Accuracy (%)"] = (
    results_df["Validation Accuracy"] * 100
)

print(results_df)

# Best Model Find
best_row = results_df.loc[
    results_df["Validation Accuracy"].idxmax()
]

print(" BEST MODEL")
print("Model:", best_row["Model"])
print(
    "Validation Accuracy:",
    f"{best_row['Accuracy (%)']:.2f}%"
)

# comparison graph
import matplotlib.pyplot as plt

plt.figure(figsize=(10, 6))

plt.bar(
    results_df["Model"],
    results_df["Accuracy (%)"]
)

plt.xlabel("Model")
plt.ylabel("Validation Accuracy (%)")
plt.title("Traffic Sign Recognition Model Comparison")

plt.xticks(
    rotation=20,
    ha="right"
)

plt.tight_layout()
plt.show()

# Result
os.makedirs("outputs", exist_ok=True)

results_df.to_csv(
    "outputs/model_comparison.csv",
    index=False
)

print("Comparison saved successfully!")