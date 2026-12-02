
import os
import numpy as np
import torch
from torchvision import transforms
from torch.utils.data import DataLoader
from medmnist import DermaMNIST

# Configuration
IMAGE_SIZE = 64
BATCH_SIZE = 32

os.makedirs("data/dermamnist", exist_ok=True)

# Transform images to 64x64 tensors normalized to [-1, 1]
image_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])

# Load datasets
train_dataset = DermaMNIST(
    split="train",
    download=True,
    as_rgb=True,
    transform=image_transform
)

val_dataset = DermaMNIST(
    split="val",
    download=True,
    as_rgb=True,
    transform=image_transform
)

test_dataset = DermaMNIST(
    split="test",
    download=True,
    as_rgb=True,
    transform=image_transform
)

# Create data loaders
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# Inspect one training batch
images, labels = next(iter(train_loader))

print("Preprocessing completed!")
print("Training batch shape:", images.shape)
print("Labels shape:", labels.shape)
print("Image size:", images.shape[2], "x", images.shape[3])
print("Pixel value range:",
      images.min().item(), "to", images.max().item())

# Save a small preprocessed batch for later inspection
torch.save(
    {
        "images": images,
        "labels": labels
    },
    "data/dermamnist/preprocessed_sample.pt"
)

print("Sample batch saved successfully!")
