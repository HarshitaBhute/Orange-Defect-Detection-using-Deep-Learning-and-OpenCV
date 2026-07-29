import os
import pandas as pd
import matplotlib.pyplot as plt

# Dataset path
dataset_path = "dataset/train"

# Store class names and image counts
classes = []
counts = []

for class_name in os.listdir(dataset_path):
    class_path = os.path.join(dataset_path, class_name)

    if os.path.isdir(class_path):
        image_count = len([
            img for img in os.listdir(class_path)
            if img.lower().endswith((".jpg", ".jpeg", ".png"))
        ])

        classes.append(class_name)
        counts.append(image_count)

# Create DataFrame
df = pd.DataFrame({
    "Class": classes,
    "Number of Images": counts
})

print("\nDataset Summary")
print(df)

print("\nTotal Images:", sum(counts))
print("Total Classes:", len(classes))

# Save CSV
df.to_csv("dataset_summary.csv", index=False)

# Create bar graph
plt.figure(figsize=(8,5))
plt.bar(classes, counts)
plt.title("Dataset Class Distribution")
plt.xlabel("Classes")
plt.ylabel("Number of Images")

plt.tight_layout()

plt.savefig("dataset_distribution.png")
plt.show()