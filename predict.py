import tensorflow as tf
import numpy as np
import cv2

# Load trained model
model = tf.keras.models.load_model("orange_classifier.keras")

# Class names
classes = [
    "blackspot",
    "canker",
    "fresh",
    "grenning"
]

# Image path
image_path = "dataset/test/fresh/f (1).png"   # Change this to any image

# Read image
img = cv2.imread(image_path)

if img is None:
    print("Image not found!")
    exit()

img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img = cv2.resize(img, (224,224))

img = img.astype("float32") / 255.0

img = np.expand_dims(img, axis=0)

prediction = model.predict(img)

index = np.argmax(prediction)

confidence = np.max(prediction) * 100

print("\nPrediction :", classes[index])
print("Confidence : {:.2f}%".format(confidence))