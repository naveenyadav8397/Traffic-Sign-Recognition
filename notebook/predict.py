import numpy as np
import tensorflow as tf
from PIL import Image
import os 
import random

MODEL_PATH = "models/best_traffic_sign_cnn_v2.keras"

IMG_SIZE = (64, 64)

model = tf.keras.models.load_model(MODEL_PATH)

print("Best CNN model loaded successfully!")

# Prediction Function
def predict_traffic_sign(image_path):

    image = Image.open(image_path).convert("RGB")

    image = image.resize(IMG_SIZE)

    image_array = np.array(image)

    image_array = image_array.astype("float32") / 255.0

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    predictions = model.predict(
        image_array,
        verbose=0
    )

    predicted_class = np.argmax(predictions[0])

    confidence = np.max(predictions[0])

    print("Predicted Class:", predicted_class)
    print("Confidence:", f"{confidence * 100:.2f}%")

    return predicted_class, confidence

# sign classes add
class_names = {
    0: "Speed limit 20 km/h",
    1: "Speed limit 30 km/h",
    2: "Speed limit 50 km/h",
    3: "Speed limit 60 km/h",
    4: "Speed limit 70 km/h",
    5: "Speed limit 80 km/h",
    6: "End of speed limit 80 km/h",
    7: "Speed limit 100 km/h",
    8: "Speed limit 120 km/h",
    9: "No passing",
    10: "No passing for vehicles over 3.5 tons",
    11: "Right-of-way at next intersection",
    12: "Priority road",
    13: "Yield",
    14: "Stop",
    15: "No vehicles",
    16: "Vehicles over 3.5 tons prohibited",
    17: "No entry",
    18: "General caution",
    19: "Dangerous curve left",
    20: "Dangerous curve right",
    21: "Double curve",
    22: "Bumpy road",
    23: "Slippery road",
    24: "Road narrows on the right",
    25: "Road work",
    26: "Traffic signals",
    27: "Pedestrians",
    28: "Children crossing",
    29: "Bicycles crossing",
    30: "Beware of ice/snow",
    31: "Wild animals crossing",
    32: "End of all speed and passing limits",
    33: "Turn right ahead",
    34: "Turn left ahead",
    35: "Ahead only",
    36: "Go straight or right",
    37: "Go straight or left",
    38: "Keep right",
    39: "Keep left",
    40: "Roundabout mandatory",
    41: "End of no passing",
    42: "End of no passing by vehicles over 3.5 tons"
}

print("43 traffic sign classes loaded!")

# Test image
image_path = "data/GTSRB/Test/00000.png"

predicted_class, confidence = predict_traffic_sign(image_path)
print("Traffic Sign:", class_names[predicted_class])

import matplotlib.pyplot as plt
image = Image.open(image_path)

plt.figure(figsize=(6, 6))
plt.imshow(image)

plt.title(
    f"{class_names[predicted_class]}\n"
    f"Confidence: {confidence * 100:.2f}%"
)

plt.axis("off")
plt.show()

# Top 3 prediction function
def top_3_predictions(image_path):

    image = Image.open(image_path).convert("RGB")
    image = image.resize(IMG_SIZE)

    image_array = np.array(image).astype("float32") / 255.0
    image_array = np.expand_dims(image_array, axis=0)

    predictions = model.predict(
        image_array,
        verbose=0
    )[0]

    top_3_indices = np.argsort(predictions)[-3:][::-1]

    print("\n===== TOP 3 PREDICTIONS =====")

    for rank, class_id in enumerate(top_3_indices, start=1):

        confidence = predictions[class_id]

        print(
            f"{rank}. {class_names[class_id]} "
            f"→ {confidence * 100:.2f}%"
        )

    return top_3_indices, predictions

top_3_predictions(
    "data/GTSRB/Test/00000.png"
)

top_indices, predictions = top_3_predictions(
    "data/GTSRB/Test/00000.png"
)

image = Image.open(
    "data/GTSRB/Test/00000.png"
)

plt.figure(figsize=(7, 7))
plt.imshow(image)

plt.title(
    f"Prediction: {class_names[top_indices[0]]}\n"
    f"Confidence: {predictions[top_indices[0]] * 100:.2f}%"
)

plt.axis("off")
plt.show()

# Multiple Images

all_test_images = []

for file in os.listdir("data/GTSRB/Test"):
    if file.lower().endswith((".png", ".jpg", ".jpeg")):
        all_test_images.append(
            os.path.join("data/GTSRB/Test", file)
        )

random_images = random.sample(
    all_test_images,
    10
)

print("Selected images:", len(random_images))

for image_path in random_images:

    predicted_class, confidence = predict_traffic_sign(
        image_path
    )

    print(
        "Image:",
        os.path.basename(image_path)
    )

    print(
        "Sign:",
        class_names[predicted_class]
    )

    print(
        "Confidence:",
        f"{confidence * 100:.2f}%"
    )

    print("-" * 50)