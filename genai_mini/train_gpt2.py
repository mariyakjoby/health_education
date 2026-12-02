import truststore
truststore.inject_into_ssl()
import os
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM

# -----------------------------
# Configuration
# -----------------------------
MODEL_NAME = "gpt2"
DATA_DIR = "data"
OUTPUT_DIR = "outputs/gpt2_health_model"

MAX_LENGTH = 64
BATCH_SIZE = 1
EPOCHS = 1
LEARNING_RATE = 5e-5
MAX_TRAIN_SAMPLES = 100

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", DEVICE)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------------
# Load datasets
# -----------------------------
def load_sentences(filename):
    path = os.path.join(DATA_DIR, filename)

    with open(path, "r", encoding="utf-8") as file:
        return [line.strip() for line in file if line.strip()]

train_texts = load_sentences("corpus_train.txt")
val_texts = load_sentences("corpus_val.txt")

# Use a small subset for the first training run
train_texts = train_texts[:MAX_TRAIN_SAMPLES]
val_texts = val_texts[:50]

print("Training examples:", len(train_texts))
print("Validation examples:", len(val_texts))

# -----------------------------
# Load GPT-2 tokenizer and model
# -----------------------------
print("\nLoading GPT-2...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
model.config.pad_token_id = tokenizer.pad_token_id
model.to(DEVICE)

# -----------------------------
# Dataset
# -----------------------------
class HealthDataset(Dataset):
    def __init__(self, texts):
        self.encodings = tokenizer(
            texts,
            max_length=MAX_LENGTH,
            truncation=True,
            padding="max_length",
            return_tensors="pt"
        )

    def __len__(self):
        return len(self.encodings["input_ids"])

    def __getitem__(self, index):
        input_ids = self.encodings["input_ids"][index]
        attention_mask = self.encodings["attention_mask"][index]

        labels = input_ids.clone()
        labels[attention_mask == 0] = -100

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels
        }

train_dataset = HealthDataset(train_texts)
val_dataset = HealthDataset(val_texts)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE
)

# -----------------------------
# Optimizer
# -----------------------------
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)

# -----------------------------
# Training
# -----------------------------
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    print(f"\nEpoch {epoch + 1}/{EPOCHS}")

    for step, batch in enumerate(train_loader):
        batch = {key: value.to(DEVICE) for key, value in batch.items()}

        optimizer.zero_grad()

        outputs = model(**batch)
        loss = outputs.loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()

        if (step + 1) % 25 == 0:
            print(
                f"Step {step + 1}/{len(train_loader)} "
                f"Loss: {loss.item():.4f}"
            )

    average_train_loss = total_loss / len(train_loader)

    # Validation
    model.eval()
    val_loss = 0

    with torch.no_grad():
        for batch in val_loader:
            batch = {key: value.to(DEVICE) for key, value in batch.items()}
            outputs = model(**batch)
            val_loss += outputs.loss.item()

    average_val_loss = val_loss / len(val_loader)

    print("Training loss:", round(average_train_loss, 4))
    print("Validation loss:", round(average_val_loss, 4))

    with open(os.path.join(OUTPUT_DIR, "training_log.txt"), "a") as log:
        log.write(
            f"Epoch {epoch + 1}: "
            f"train_loss={average_train_loss:.4f}, "
            f"val_loss={average_val_loss:.4f}\n"
        )

# -----------------------------
# Save model
# -----------------------------
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("\nGPT-2 training completed!")
print("Model saved in:", OUTPUT_DIR)

# -----------------------------
# Generate sample text
# -----------------------------
model.eval()

prompts = [
    "Healthy skin is important because",
    "Sun protection helps people",
    "A balanced diet supports"
]

with open(os.path.join(OUTPUT_DIR, "generated_samples.txt"), "w", encoding="utf-8") as file:
    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)

        with torch.no_grad():
            generated = model.generate(
                **inputs,
                max_new_tokens=60,
                do_sample=True,
                temperature=0.8,
                top_p=0.9,
                repetition_penalty=1.2,
                pad_token_id=tokenizer.eos_token_id
            )

        result = tokenizer.decode(generated[0], skip_special_tokens=True)

        print("\nPrompt:", prompt)
        print("Generated:", result)

        file.write(result + "\n\n")

print("\nGenerated samples saved successfully!")