import os
import random

# Reproducibility
random.seed(42)

DATA_DIR = "data"

# Input files
medline_file = os.path.join(DATA_DIR, "medlineplus_sentences.txt")
own_file = os.path.join(DATA_DIR, "own_sentences.txt")

# Read files
def read_sentences(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]

medline_sentences = read_sentences(medline_file)
own_sentences = read_sentences(own_file)

# Combine and remove duplicates
all_sentences = list(dict.fromkeys(medline_sentences + own_sentences))

# Shuffle
random.shuffle(all_sentences)

# Split dataset: 80% training, 10% validation, 10% testing
total = len(all_sentences)

train_end = int(total * 0.80)
val_end = int(total * 0.90)

train = all_sentences[:train_end]
validation = all_sentences[train_end:val_end]
test = all_sentences[val_end:]

# Save files
files = {
    "corpus_train.txt": train,
    "corpus_val.txt": validation,
    "corpus_test.txt": test
}

for filename, sentences in files.items():
    path = os.path.join(DATA_DIR, filename)

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(sentences))

    print(f"{filename}: {len(sentences)} sentences")

print("\nDataset preparation completed!")
print("Total unique sentences:", total)
print("Training:", len(train))
print("Validation:", len(validation))
print("Testing:", len(test))