import os
import re
import html
import requests
import xml.etree.ElementTree as ET
import nltk
from nltk.tokenize import sent_tokenize

# Project folders
ROOT = os.getcwd()
DATA_DIR = os.path.join(ROOT, "data")
os.makedirs(DATA_DIR, exist_ok=True)

# Download sentence tokenizer resources
nltk.download("punkt")
nltk.download("punkt_tab")

# Health topics for MedlinePlus
TOPICS = [
    "skin health", "sun safety", "skin cancer", "eczema",
    "psoriasis", "acne", "moles", "sunburn",
    "nutrition", "healthy eating", "vitamin d", "exercise",
    "physical activity", "sleep", "stress", "hydration",
    "diabetes", "high blood pressure", "heart health", "obesity",
    "smoking", "alcohol", "vaccines", "hand washing",
    "allergies", "asthma", "dental health", "eye health",
    "hearing", "bone health", "arthritis", "back pain",
    "mental health", "anxiety", "depression", "pregnancy",
    "child health", "aging", "first aid", "infections",
    "cholesterol", "kidney health", "liver health", "thyroid",
    "cancer screening", "wound care", "insect bites", "rashes",
    "hair loss", "nail health", "foot health", "food safety",
    "healthy weight", "salt and sodium", "fiber", "fitness",
    "meditation", "public health", "medical tests", "health literacy"
]

def fetch(term, retmax=4):
    url = "https://wsearch.nlm.nih.gov/ws/query"

    params = {
        "db": "healthTopics",
        "term": term,
        "retmax": retmax
    }

    try:
        response = requests.get(url, params=params, timeout=30)
        response.raise_for_status()

        root = ET.fromstring(response.content)
        summaries = []

        for doc in root.iter("document"):
            for content in doc.findall("content"):
                if content.get("name") == "FullSummary":
                    text = content.text or ""
                    text = html.unescape(text)
                    text = re.sub(r"<[^>]+>", " ", text)
                    summaries.append(text)

        return summaries

    except Exception as error:
        print(f"Error fetching {term}: {error}")
        return []

# Collect summaries
raw = []

for topic in TOPICS:
    print("Downloading:", topic)
    raw.extend(fetch(topic))

print("\nTotal summaries downloaded:", len(raw))

# Extract sentences
sentences = []

for document in raw:
    document = re.sub(r"\s+", " ", document).strip()

    for sentence in sent_tokenize(document):
        sentence = sentence.strip()

        if 6 <= len(sentence.split()) <= 60:
            sentences.append(sentence)

# Remove duplicates
sentences = list(dict.fromkeys(sentences))

# Save corpus
output_file = os.path.join(DATA_DIR, "medlineplus_sentences.txt")

with open(output_file, "w", encoding="utf-8") as file:
    file.write("\n".join(sentences))

print("\nUnique sentences collected:", len(sentences))
print("Saved to:", output_file)

if len(sentences) < 800:
    print("WARNING: Fewer than 800 sentences. More topics may be needed.")
else:
    print("SUCCESS: At least 800 sentences collected.")