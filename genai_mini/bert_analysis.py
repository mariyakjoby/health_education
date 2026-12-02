
import truststore
truststore.inject_into_ssl()

import os
import csv
import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics.pairwise import cosine_similarity

# Project settings
MODEL_NAME = "bert-base-uncased"
INPUT_FILE = "data/corpus_test.txt"
OUTPUT_DIR = "outputs"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "bert_similarity_results.csv")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Load BERT
print("\nLoading BERT model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME)
model.to(device)
model.eval()

# Read test sentences
with open(INPUT_FILE, "r", encoding="utf-8") as file:
    sentences = [
        line.strip()
        for line in file
        if line.strip()
    ]

# Keep a manageable number for CPU processing
sentences = sentences[:100]

print("Number of sentences:", len(sentences))

# Generate sentence embeddings
def get_embeddings(texts):
    embeddings = []

    with torch.no_grad():
        for text in texts:
            inputs = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=128
            )

            inputs = {
                key: value.to(device)
                for key, value in inputs.items()
            }

            outputs = model(**inputs)

            # Mean pooling over non-padding tokens
            token_embeddings = outputs.last_hidden_state
            mask = inputs["attention_mask"].unsqueeze(-1)

            summed = (token_embeddings * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1)

            sentence_embedding = summed / counts
            embeddings.append(sentence_embedding.cpu().numpy()[0])

    return embeddings


print("\nGenerating BERT embeddings...")
embeddings = get_embeddings(sentences)

# Calculate pairwise cosine similarity
similarity_matrix = cosine_similarity(embeddings)

# Save the most similar sentence pairs
results = []

for i in range(len(sentences)):
    for j in range(i + 1, len(sentences)):
        results.append({
            "sentence_1": sentences[i],
            "sentence_2": sentences[j],
            "similarity": float(similarity_matrix[i][j])
        })

results.sort(
    key=lambda item: item["similarity"],
    reverse=True
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=[
            "sentence_1",
            "sentence_2",
            "similarity"
        ]
    )
    writer.writeheader()
    writer.writerows(results)

# Display top five pairs
print("\nTop 5 similar health sentence pairs:")

for index, result in enumerate(results[:5], start=1):
    print(f"\nPair {index}")
    print("Sentence 1:", result["sentence_1"])
    print("Sentence 2:", result["sentence_2"])
    print("Similarity:", round(result["similarity"], 4))

print("\nBERT analysis completed!")
print("Results saved to:", OUTPUT_FILE)
