
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.utils import save_image
from medmnist import DermaMNIST

# Configuration
IMAGE_SIZE = 64
LATENT_DIM = 128
BATCH_SIZE = 32
EPOCHS = 1
MAX_BATCHES = 20
LEARNING_RATE = 0.0002

DEVICE = torch.device("cpu")
os.makedirs("outputs/vae", exist_ok=True)

# Dataset
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor()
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

# VAE model
class VAE(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * IMAGE_SIZE * IMAGE_SIZE, 1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU()
        )

        self.fc_mu = nn.Linear(512, LATENT_DIM)
        self.fc_logvar = nn.Linear(512, LATENT_DIM)

        self.decoder = nn.Sequential(
            nn.Linear(LATENT_DIM, 512),
            nn.ReLU(),
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Linear(1024, 3 * IMAGE_SIZE * IMAGE_SIZE),
            nn.Sigmoid()
        )

    def encode(self, x):
        features = self.encoder(x)
        return self.fc_mu(features), self.fc_logvar(features)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        epsilon = torch.randn_like(std)
        return mu + epsilon * std

    def decode(self, z):
        output = self.decoder(z)
        return output.view(-1, 3, IMAGE_SIZE, IMAGE_SIZE)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar


model = VAE().to(DEVICE)
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

# VAE loss
def vae_loss(reconstructed, original, mu, logvar):
    reconstruction_loss = nn.functional.binary_cross_entropy(
        reconstructed,
        original,
        reduction="sum"
    )

    kl_loss = -0.5 * torch.sum(
        1 + logvar - mu.pow(2) - logvar.exp()
    )

    return reconstruction_loss + kl_loss

# Training
model.train()

for epoch in range(EPOCHS):
    total_loss = 0

    for batch_index, (images, labels) in enumerate(loader):
        if batch_index >= MAX_BATCHES:
            break

        images = images.to(DEVICE)

        optimizer.zero_grad()

        reconstructed, mu, logvar = model(images)

        loss = vae_loss(
            reconstructed,
            images,
            mu,
            logvar
        )

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        print(
            f"Epoch {epoch+1}, "
            f"Batch {batch_index+1}, "
            f"Loss: {loss.item():.2f}"
        )

    print(
        f"Epoch {epoch+1} average loss: "
        f"{total_loss / (batch_index + 1):.2f}"
    )

# Generate images
model.eval()

with torch.no_grad():
    noise = torch.randn(16, LATENT_DIM)
    generated = model.decode(noise)

    save_image(
        generated,
        "outputs/vae/generated_images.png",
        nrow=4
    )

# Save model
torch.save(
    model.state_dict(),
    "outputs/vae/vae_model.pth"
)

print("\nVAE training completed!")
print("Generated images and model saved.")
