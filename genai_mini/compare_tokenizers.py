import os
import pandas as pd
from transformers import AutoTokenizer

DATA_DIR = "data"

# Load training corpus
train_path = os.path.join(DATA_DIR, "corpus_train.txt")

with open(train_path, "r", encoding="utf-8") as f:
    sentences = [line.strip() for line in f if line.strip()]

print("Training sentences:", len(sentences))

# Load tokenizers
print("\nLoading BPE tokenizer...")
bpe = AutoTokenizer.from_pretrained("gpt2")

print("Loading WordPiece tokenizer...")
wordpiece = AutoTokenizer.from_pretrained("bert-base-uncased")

# Tokenizer evaluation
def evaluate_tokenizer(name, tokenizer, texts):
    token_counts = []
    unknown_count = 0

    for text in texts:
        tokens = tokenizer.tokenize(text)
        token_counts.append(len(tokens))
        unknown_count += tokens.count(tokenizer.unk_token) if tokenizer.unk_token else 0

    return {
        "Tokenizer": name,
        "Vocabulary Size": len(tokenizer),
        "Total Tokens": sum(token_counts),
        "Average Tokens per Sentence": round(sum(token_counts) / len(token_counts), 2),
        "Maximum Tokens per Sentence": max(token_counts),
        "Unknown Tokens": unknown_count
    }

results = [
    evaluate_tokenizer("BPE (GPT-2)", bpe, sentences),
    evaluate_tokenizer("WordPiece (BERT)", wordpiece, sentences)
]

df = pd.DataFrame(results)

print("\nTOKENIZER COMPARISON")
print(df.to_string(index=False))

# Save results
output_path = os.path.join("outputs", "tokenizer_comparison.csv")
os.makedirs("outputs", exist_ok=True)
df.to_csv(output_path, index=False)

print("\nResults saved to:", output_path)

# Show examples
examples = sentences[:5]

print("\nTOKENIZATION EXAMPLES")

for sentence in examples:
    print("\nSentence:", sentence)
    print("BPE:", bpe.tokenize(sentence))
    print("WordPiece:", wordpiece.tokenize(sentence))