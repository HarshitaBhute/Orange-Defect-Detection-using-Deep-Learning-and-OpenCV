import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# Create outputs folder
os.makedirs("outputs", exist_ok=True)

# Change this image to test different oranges
image_path = "dataset/test/blackspot/b (1).jpg"

# Read image
image = cv2.imread(image_path)

if image is None:
    print("Image not found!")
    exit()

# Resize image
image = cv2.resize(image, (400, 400))

# Convert to RGB
rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Convert to HSV
hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

# Threshold for dark spoiled regions
lower = np.array([0, 0, 0])
upper = np.array([180, 255, 80])

mask = cv2.inRange(hsv, lower, upper)

# Remove noise
kernel = np.ones((5,5), np.uint8)

mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

# Count pixels
spoiled_pixels = cv2.countNonZero(mask)
total_pixels = mask.shape[0] * mask.shape[1]

spoilage = (spoiled_pixels / total_pixels) * 100

print(f"Total Pixels      : {total_pixels}")
print(f"Spoiled Pixels    : {spoiled_pixels}")
print(f"Spoilage Percent  : {spoilage:.2f}%")

# Highlight spoiled region
output = rgb.copy()

contours, _ = cv2.findContours(
    mask,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

for cnt in contours:
    if cv2.contourArea(cnt) > 100:
        cv2.drawContours(output, [cnt], -1, (255,0,0), 2)

# Save output
plt.figure(figsize=(10,5))

plt.subplot(1,2,1)
plt.imshow(rgb)
plt.title("Original")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(output)
plt.title(f"Spoilage = {spoilage:.2f}%")
plt.axis("off")

plt.tight_layout()

plt.savefig("outputs/spoilage.png")

plt.show()