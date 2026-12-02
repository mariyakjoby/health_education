
import os
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torchvision.utils import save_image

# Configuration
LATENT_DIM = 100
IMAGE_SIZE = 64
CHANNELS = 3
EPOCHS = 2
BATCH_SIZE = 32
LEARNING_RATE = 0.0002

DEVICE = torch.device("cpu")

os.makedirs("outputs/fc_gan", exist_ok=True)

# Load preprocessed images
saved_data = torch.load(
    "data/dermamnist/preprocessed_sample.pt",
    map_location=DEVICE,
    weights_only=True
)

real_images = saved_data["images"]

# Generator
class Generator(nn.Module):
    def __init__(self):
        super().__init__()

        self.model = nn.Sequential(
            nn.Linear(LATENT_DIM, 256),
            nn.ReLU(True),
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(True),
            nn.Linear(512, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(True),
            nn.Linear(1024, CHANNELS * IMAGE_SIZE * IMAGE_SIZE),
            nn.Tanh()
        )

    def forward(self, z):
        output = self.model(z)
        return output.view(-1, CHANNELS, IMAGE_SIZE, IMAGE_SIZE)


# Discriminator
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()

        self.model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(CHANNELS * IMAGE_SIZE * IMAGE_SIZE, 1024),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(1024, 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 1),
            nn.Sigmoid()
        )

    def forward(self, image):
        return self.model(image)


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

# Training using the available preprocessed sample batch
for epoch in range(EPOCHS):
    real = real_images.to(DEVICE)
    batch_size = real.size(0)

    real_labels = torch.ones(batch_size, 1)
    fake_labels = torch.zeros(batch_size, 1)

    # Train discriminator
    optimizer_D.zero_grad()

    output_real = discriminator(real)
    loss_real = criterion(output_real, real_labels)

    noise = torch.randn(batch_size, LATENT_DIM)
    fake_images = generator(noise)

    output_fake = discriminator(fake_images.detach())
    loss_fake = criterion(output_fake, fake_labels)

    loss_D = loss_real + loss_fake
    loss_D.backward()
    optimizer_D.step()

    # Train generator
    optimizer_G.zero_grad()

    noise = torch.randn(batch_size, LATENT_DIM)
    generated_images = generator(noise)

    output = discriminator(generated_images)
    loss_G = criterion(output, real_labels)

    loss_G.backward()
    optimizer_G.step()

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] "
        f"Discriminator Loss: {loss_D.item():.4f} "
        f"Generator Loss: {loss_G.item():.4f}"
    )

    save_image(
        generated_images.detach(),
        f"outputs/fc_gan/generated_epoch_{epoch+1}.png",
        nrow=8,
        normalize=True
    )

# Save model weights
torch.save(
    generator.state_dict(),
    "outputs/fc_gan/generator.pth"
)

torch.save(
    discriminator.state_dict(),
    "outputs/fc_gan/discriminator.pth"
)

print("\nFC-GAN training completed!")
print("Generated images and model weights saved.")
