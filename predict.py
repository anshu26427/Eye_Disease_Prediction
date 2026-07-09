import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
import matplotlib.pyplot as plt
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

# -----------------------------
# Load Model
# -----------------------------
model = tf.keras.models.load_model("Eye_Disease_CNN.keras")

# -----------------------------
# Class Names
# Change these if your dataset has different class names
# -----------------------------
class_names = [
    "Bulging_Eyes",
    "Cataracts",
    "Crossed_Eyes",
    "Glaucoma",
    "Uveitis"
]

# -----------------------------
# Image Path
# -----------------------------
img_path = input("Enter image path: ")

if not os.path.exists(img_path):
    print("Image not found!")
    exit()

# -----------------------------
# Load Image
# -----------------------------
img = image.load_img(img_path, target_size=(224,224))

img_array = image.img_to_array(img)

img_array = img_array/255.0

img_array = np.expand_dims(img_array, axis=0)

# -----------------------------
# Prediction
# -----------------------------
prediction = model.predict(img_array)

predicted_index = np.argmax(prediction)

confidence = np.max(prediction)*100

print("\nPrediction :", class_names[predicted_index])

print("Confidence : {:.2f}%".format(confidence))

# -----------------------------
# Display Image
# -----------------------------
plt.imshow(img)

plt.title(
    f"{class_names[predicted_index]} ({confidence:.2f}%)"
)

plt.axis("off")

plt.show()