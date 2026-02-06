import pdfplumber
import boto3
import faiss
import numpy as np
import pickle
import json
import time
import re

#  Config 
PDF_PATH = "book.pdf"
INDEX_PATH = "faiss.index"
META_PATH = "meta.pkl"
REGION = "us-east-1"

# Bedrock 
bedrock = boto3.client("bedrock-runtime", region_name=REGION)

# ---------- Embeddings (Titan ONLY) ----------
def get_embedding(text):
    response = bedrock.invoke_model(
        modelId="amazon.titan-embed-text-v2:0",
        contentType="application/json",
        accept="application/json",
        body=json.dumps({
            "inputText": text
        })
    )
    result = json.loads(response["body"].read())
    return np.array(result["embedding"], dtype="float32")


#  Chunking 
def chunk_text(text, chunk_size=800, overlap=150):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


#  Ingestion 
print("📖 Reading PDF and creating chunks...")

documents = []
current_chapter = None

with pdfplumber.open(PDF_PATH) as pdf:
    for page_num, page in enumerate(pdf.pages, start=1):
        text = page.extract_text()
        if not text:
            continue

        # Detect chapter headings
        chapter_match = re.search(r"chapter\s+(\d+)", text.lower())
        if chapter_match:
            current_chapter = int(chapter_match.group(1))

        for chunk in chunk_text(text):
            documents.append({
                "text": chunk,
                "page": page_num,
                "chapter": current_chapter
            })

print(f"✂️ Created {len(documents)} chunks")

#  Embedding
embeddings = []
metadata = []

print("🔢 Generating embeddings...")

for i, doc in enumerate(documents):
    try:
        emb = get_embedding(doc["text"])
        embeddings.append(emb)
        metadata.append(doc)

        if (i + 1) % 10 == 0:
            print(f"Processed {i + 1}/{len(documents)} chunks")

        time.sleep(0.1)  # avoid throttling

    except Exception as e:
        print(f"⚠️ Error on chunk {i}: {e}")

# ---------- FAISS ----------
embedding_dim = embeddings[0].shape[0]
index = faiss.IndexFlatL2(embedding_dim)
index.add(np.array(embeddings))

faiss.write_index(index, INDEX_PATH)

with open(META_PATH, "wb") as f:
    pickle.dump(metadata, f)

print("✅ Ingestion complete.")
print(f"📐 Embedding dimension: {embedding_dim}")
print("📦 FAISS index and metadata saved.")

