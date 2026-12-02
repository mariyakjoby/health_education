
import truststore
truststore.inject_into_ssl()

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import medmnist
from medmnist import DermaMNIST
from torchvision import transforms

# Create output folders
os.makedirs("data/dermamnist", exist_ok=True)
os.makedirs("outputs/dermamnist_samples", exist_ok=True)

# Dataset information
info = medmnist.INFO["dermamnist"]
print("Dataset:", info["description"])
print("Classes:", info["label"])

# Load training, validation and test datasets
train_dataset = DermaMNIST(
    split="train",
    download=True,
    as_rgb=True
)

val_dataset = DermaMNIST(
    split="val",
    download=True,
    as_rgb=True
)

test_dataset = DermaMNIST(
    split="test",
    download=True,
    as_rgb=True
)

print("\nDataset downloaded successfully!")
print("Training images:", len(train_dataset))
print("Validation images:", len(val_dataset))
print("Testing images:", len(test_dataset))

# Save labels and class names
class_names = info["label"]
with open("data/dermamnist/class_names.txt", "w", encoding="utf-8") as f:
    for label, name in class_names.items():
        f.write(f"{label}: {name}\n")

# Save a small sample of images
for i in range(min(10, len(train_dataset))):
    image, label = train_dataset[i]
    image.save(f"outputs/dermamnist_samples/sample_{i}.png")

# Save dataset counts
counts = {
    "split": ["train", "validation", "test"],
    "images": [
        len(train_dataset),
        len(val_dataset),
        len(test_dataset)
    ]
}

pd.DataFrame(counts).to_csv(
    "outputs/dermamnist_dataset_counts.csv",
    index=False
)

print("\nClass names saved.")
print("10 sample images saved.")
print("Dataset counts saved.")
print("\nDermaMNIST preparation completed!")
