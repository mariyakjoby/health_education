
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.utils import save_image
from medmnist import DermaMNIST

# Configuration
LATENT_DIM = 100
NUM_CLASSES = 7
IMAGE_SIZE = 64
CHANNELS = 3
BATCH_SIZE = 16
EPOCHS = 1
LEARNING_RATE = 0.0002
MAX_BATCHES = 20

DEVICE = torch.device("cpu")
os.makedirs("outputs/conditional_dcgan", exist_ok=True)

# Load and preprocess DermaMNIST
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

dataset = DermaMNIST(
    split="train",
    download=True,
    as_rgb=True,
    transform=transform
)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

# Generator
class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.label_embedding = nn.Embedding(NUM_CLASSES, 50)

        self.fc = nn.Linear(LATENT_DIM + 50, 256 * 8 * 8)

        self.net = nn.Sequential(
            nn.BatchNorm2d(256),
            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            nn.Conv2d(32, CHANNELS, 3, 1, 1),
            nn.Tanh()
        )

    def forward(self, noise, labels):
        label_vector = self.label_embedding(labels)
        x = torch.cat((noise, label_vector), dim=1)
        x = self.fc(x)
        x = x.view(-1, 256, 8, 8)
        return self.net(x)


# Discriminator
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()

        self.label_embedding = nn.Embedding(NUM_CLASSES, IMAGE_SIZE * IMAGE_SIZE)

        self.net = nn.Sequential(
            nn.Conv2d(CHANNELS + 1, 64, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Flatten(),
            nn.Linear(256 * 8 * 8, 1),
            nn.Sigmoid()
        )

    def forward(self, images, labels):
        label_map = self.label_embedding(labels)
        label_map = label_map.view(-1, 1, IMAGE_SIZE, IMAGE_SIZE)
        x = torch.cat((images, label_map), dim=1)
        return self.net(x)


generator = Generator().to(DEVICE)
discriminator = Discriminator().to(DEVICE)

criterion = nn.BCELoss()

optimizer_G = torch.optim.Adam(
    generator.parameters(),
    lr=LEARNING_RATE,
    betas=(0.5, 0.999)
)

optimizer_D = torch.optim.Adam(
    discriminator.parameters(),
    lr=LEARNING_RATE,
    betas=(0.5, 0.999)
)

# Train for a small number of batches
generator.train()
discriminator.train()

for epoch in range(EPOCHS):
    for batch_index, (real_images, labels) in enumerate(loader):
        if batch_index >= MAX_BATCHES:
            break

        real_images = real_images.to(DEVICE)
        labels = labels.view(-1).long().to(DEVICE)
        batch_size = real_images.size(0)

        real_targets = torch.ones(batch_size, 1)
        fake_targets = torch.zeros(batch_size, 1)

        # Train discriminator
        optimizer_D.zero_grad()

        real_output = discriminator(real_images, labels)
        loss_real = criterion(real_output, real_targets)

        noise = torch.randn(batch_size, LATENT_DIM)
        fake_images = generator(noise, labels)

        fake_output = discriminator(fake_images.detach(), labels)
        loss_fake = criterion(fake_output, fake_targets)

        loss_D = loss_real + loss_fake
        loss_D.backward()
        optimizer_D.step()

        # Train generator
        optimizer_G.zero_grad()

        noise = torch.randn(batch_size, LATENT_DIM)
        generated = generator(noise, labels)

        output = discriminator(generated, labels)
        loss_G = criterion(output, real_targets)

        loss_G.backward()
        optimizer_G.step()

        print(
            f"Epoch {epoch+1}, Batch {batch_index+1}, "
            f"D Loss: {loss_D.item():.4f}, "
            f"G Loss: {loss_G.item():.4f}"
        )

# Generate one image for each class
generator.eval()

with torch.no_grad():
    noise = torch.randn(NUM_CLASSES, LATENT_DIM)
    labels = torch.arange(NUM_CLASSES)
    generated = generator(noise, labels)

    save_image(
        generated,
        "outputs/conditional_dcgan/generated_classes.png",
        nrow=NUM_CLASSES,
        normalize=True
    )

# Save model weights
torch.save(
    generator.state_dict(),
    "outputs/conditional_dcgan/generator.pth"
)

torch.save(
    discriminator.state_dict(),
    "outputs/conditional_dcgan/discriminator.pth"
)

print("\nConditional DCGAN training completed!")
print("Generated class images and model weights saved.")
