import os
import json
import numpy as np
import tensorflow as tf
from PIL import Image

# Paths
MODEL_PATH = "models/closet_efficientnet.keras"
CLASS_PATH = "models/class_names.json"

# Load model
print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)

# Load class names
with open(CLASS_PATH, "r") as f:
    class_names = json.load(f)
print("Model loaded successfully!")
print(f"Number of classes: {len(class_names)}")
print("Classes:", class_names)
def predict_image(image_path):

    # Load image
    image = Image.open(image_path).convert("RGB")
    image = image.resize((224, 224))

    # Convert to array
    image_array = np.array(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)

    # Prediction
    predictions = model.predict(image_array, verbose=0)
    predicted_index = np.argmax(predictions[0])
    confidence = predictions[0][predicted_index] * 100
    predicted_class = class_names[predicted_index]
    print("\n==============================")
    print("AI CLOSET PREDICTION")
    print("==============================")
    print(f"Predicted item : {predicted_class}")
    print(f"Confidence     : {confidence:.2f}%")

    # Top 5 predictions
    top_indices = np.argsort(predictions[0])[-5:][::-1]
    print("\nTop 5 predictions:")
    for index in top_indices:
        print(
            f"{class_names[index]:20s} "
            f"{predictions[0][index] * 100:.2f}%"
        )

# CHANGE THIS TO YOUR TEST IMAGE
IMAGE_PATH = "test_images/test2.jpg"
predict_image(IMAGE_PATH)