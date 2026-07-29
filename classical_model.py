import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# Create output folder
os.makedirs("outputs", exist_ok=True)

# Path of the image to test
image_path = "dataset/test/blackspot/b (1).jpg"   # Change to any image if needed

# Read image
image = cv2.imread(image_path)

if image is None:
    print("Image not found! Check the image path.")
    exit()

# Resize image
image = cv2.resize(image, (400, 400))

# Convert BGR to RGB
rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Convert RGB to HSV
hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

# Detect dark/black spoiled regions
lower = np.array([0, 0, 0])
upper = np.array([180, 255, 80])

mask = cv2.inRange(hsv, lower, upper)

# Remove noise
kernel = np.ones((5, 5), np.uint8)
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

# Find contours
contours, _ = cv2.findContours(
    mask,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

# Draw contours
output = rgb.copy()

for contour in contours:
    if cv2.contourArea(contour) > 100:
        cv2.drawContours(output, [contour], -1, (255, 0, 0), 2)

# Calculate spoilage percentage
spoiled_pixels = cv2.countNonZero(mask)
total_pixels = mask.shape[0] * mask.shape[1]

percentage = (spoiled_pixels / total_pixels) * 100

print(f"Spoilage Percentage: {percentage:.2f}%")

# Save result
cv2.imwrite(
    "outputs/classical_detection.png",
    cv2.cvtColor(output, cv2.COLOR_RGB2BGR)
)

# Display
plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.imshow(rgb)
plt.title("Original")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(mask, cmap="gray")
plt.title("Detected Defect")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(output)
plt.title(f"Spoilage: {percentage:.2f}%")
plt.axis("off")

plt.tight_layout()
plt.savefig("outputs/classical_result.png")
plt.show()