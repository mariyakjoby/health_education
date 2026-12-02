
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import medmnist
from medmnist import INFO
from torchvision import transforms
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix
)
import numpy as np
import os

# Reproducibility
torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cpu")
print("Using device:", device)

# Dataset
data_flag = "dermamnist"
info = INFO[data_flag]
DataClass = getattr(medmnist, info["python_class"])
class_names = list(info["label"].values())
num_classes = len(class_names)

transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])

train_dataset = DataClass(
    split="train",
    transform=transform,
    download=True
)

test_dataset = DataClass(
    split="test",
    transform=transform,
    download=True
)

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False
)

# Calculate class weights from training labels
train_labels = np.asarray(train_dataset.labels).reshape(-1)
class_counts = np.bincount(train_labels, minlength=num_classes)

class_weights = len(train_labels) / (
    num_classes * np.maximum(class_counts, 1)
)

class_weights = torch.tensor(
    class_weights,
    dtype=torch.float32
).to(device)

print("\nTraining class counts:")
for i, name in enumerate(class_names):
    print(f"{name}: {class_counts[i]}")

print("\nClass weights:", class_weights.cpu().numpy())

# CNN architecture
class CNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


model = CNN(num_classes).to(device)

criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = optim.Adam(model.parameters(), lr=0.0005)

# Training
epochs = 5

for epoch in range(epochs):
    model.train()
    running_loss = 0.0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.view(-1).long().to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    avg_loss = running_loss / len(train_loader)

    print(
        f"Epoch [{epoch + 1}/{epochs}], "
        f"Loss: {avg_loss:.4f}"
    )

# Evaluation
model.eval()
all_predictions = []
all_labels = []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.view(-1).long()

        outputs = model(images)
        predictions = torch.argmax(outputs, dim=1)

        all_predictions.extend(predictions.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

accuracy = accuracy_score(all_labels, all_predictions)
balanced_acc = balanced_accuracy_score(
    all_labels, all_predictions
)
macro_f1 = f1_score(
    all_labels, all_predictions,
    average="macro", zero_division=0
)

report = classification_report(
    all_labels,
    all_predictions,
    labels=list(range(num_classes)),
    target_names=class_names,
    zero_division=0
)

matrix = confusion_matrix(
    all_labels,
    all_predictions,
    labels=list(range(num_classes))
)

print("\nTest Accuracy:", round(accuracy * 100, 2), "%")
print("Balanced Accuracy:", round(balanced_acc * 100, 2), "%")
print("Macro F1-score:", round(macro_f1, 4))

print("\nClassification Report:")
print(report)

print("\nConfusion Matrix:")
print(matrix)

# Save outputs
os.makedirs("outputs/cnn", exist_ok=True)

torch.save(
    model.state_dict(),
    "outputs/cnn/cnn_weighted_model.pth"
)

with open("outputs/cnn/cnn_weighted_results.txt", "w") as f:
    f.write(f"Test Accuracy: {accuracy * 100:.2f}%\n")
    f.write(f"Balanced Accuracy: {balanced_acc * 100:.2f}%\n")
    f.write(f"Macro F1-score: {macro_f1:.4f}\n\n")
    f.write(report)
    f.write("\nConfusion Matrix:\n")
    f.write(np.array2string(matrix))

print("\nImproved CNN model and results saved!")
