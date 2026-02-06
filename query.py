import boto3
import faiss
import numpy as np
import pickle
import json

INDEX_PATH = "faiss.index"
META_PATH = "meta.pkl"
REGION = "us-east-1"

bedrock = boto3.client("bedrock-runtime", region_name=REGION)

# Embeddings using Titan
def get_embedding(text):
    response = bedrock.invoke_model(
        modelId="amazon.titan-embed-text-v2:0",
        body=json.dumps({"inputText": text}),
        contentType="application/json",
        accept="application/json"
    )
    result = json.loads(response["body"].read())
    return np.array(result["embedding"], dtype="float32")


# Load FAISS 
print(" Loading FAISS index...")
index = faiss.read_index(INDEX_PATH)

with open(META_PATH, "rb") as f:
    metadata = pickle.load(f)

def choose_k(question):
    q = question.lower()
    if "chapter" in q or "summar" in q:
        return 10
    return 3
import re

def retrieve_chapter_chunks(index, metadata, q_embedding, question, top_k=8):
    D, I = index.search(q_embedding, k=top_k * 2)

    match = re.search(r"chapter\s+(\d+)", question.lower())
    chapter_num = match.group(1) if match else None

    scored = []
    for idx in I[0]:
        score = 0
        text = metadata[idx]["text"].lower()

        if chapter_num and f"chapter {chapter_num}" in text:
            score += 10  # strong boost

        scored.append((score, idx))

    scored.sort(reverse=True)
    return [idx for _, idx in scored[:top_k]]



#  Query 
question = input("\n❓ Ask a question about the book: ")

q_embedding = get_embedding(question).reshape(1, -1)
k = choose_k(question)
# D, I = index.search(q_embedding, k=k)

indices = retrieve_chapter_chunks(index, metadata, q_embedding, question)

context = ""
sources = []
for idx in indices:
    doc = metadata[idx]
    context += f"(Page {doc['page']}): {doc['text']}\n\n"
    sources.append(doc["page"])

print("\n🔍 Retrieved context:\n")
context = ""

for idx in I[0]:
    doc = metadata[idx]
    print(f"Page {doc['page']}:")
    print(doc["text"][:300], "...\n")
    context += f"(Page {doc['page']}): {doc['text']}\n\n"

print("✅ Retrieval complete.")


# Answer generation using Claude
def ask_claude(context, question):
    prompt = f"""
You must answer using ONLY the information in the context.
If the answer is not present, say "I don't know."

Context:
{context}

Question:
{question}

Answer:
"""

    response = bedrock.invoke_model(
        modelId="anthropic.claude-3-sonnet-20240229-v1:0",
        contentType="application/json",
        accept="application/json",
        body=json.dumps({
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "max_tokens": 300,
            "temperature": 0
        })
    )

    result = json.loads(response["body"].read())
    return result["content"][0]["text"].strip()


answer = ask_claude(context, question)

print("\n📘 Answer:")
print(answer if answer else "I don't know.")
