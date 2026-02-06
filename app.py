import streamlit as st

st.set_page_config(page_title="Book Q&A (RAG)", layout="wide")

import boto3
import faiss
import numpy as np
import pickle
import json

# ---------- Config ----------
INDEX_PATH = "faiss.index"
META_PATH = "meta.pkl"
REGION = "us-east-1"

# ---------- Bedrock ----------
bedrock = boto3.client("bedrock-runtime", region_name=REGION)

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
            "anthropic_version": "bedrock-2023-05-31",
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


# FAISS LOADING
@st.cache_resource
def load_index():
    index = faiss.read_index(INDEX_PATH)
    with open(META_PATH, "rb") as f:
        metadata = pickle.load(f)
    return index, metadata

index, metadata = load_index()

# UI

st.title("📘 Ask Your Book ")

st.markdown(
    "Ask questions about the book. Answers are generated **only from the book content**."
)

question = st.text_input("❓ Ask a question")

if question:
    with st.spinner("Searching the book..."):
        q_embedding = get_embedding(question).reshape(1, -1)
        D, I = index.search(q_embedding, k=3)

        context = ""
        sources = []

        for idx in I[0]:
            doc = metadata[idx]
            context += f"(Page {doc['page']}): {doc['text']}\n\n"
            sources.append(doc["page"])

        answer = ask_claude(context, question)

    st.subheader("📘 Answer")
    st.write(answer)

    st.subheader("📄 Sources")
    st.write(f"Pages referenced: {sorted(set(sources))}")


