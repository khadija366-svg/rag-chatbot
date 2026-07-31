import streamlit as st
import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
from groq import Groq
import os
from dotenv import load_dotenv

print("Current folder:", os.getcwd())

env_loaded = load_dotenv(".env")

print("Loaded:", env_loaded)
print("Key:", os.getenv("GROQ_API_KEY"))

print("API Key:", os.getenv("GROQ_API_KEY"))


# Load FAISS
index = faiss.read_index(
    "vectorstore/faiss_index.bin"
)


# Load chunks
with open("chunks.pkl", "rb") as f:
    chunks = pickle.load(f)


# Load embedding model
embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# Groq client
client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)
print(os.getenv("GROQ_API_KEY"))


def retrieve(query, top_k=3):

    query_embedding = embedding_model.encode(
        [query]
    ).astype("float32")


    distances, indices = index.search(
        query_embedding,
        top_k
    )


    results = []

    for i in indices[0]:
        results.append(chunks[i])

    return results



def generate_answer(question, context):

    prompt = f"""
Answer the question using only the context.

Context:
{context}

Question:
{question}

Answer:
"""


    response = client.chat.completions.create(

        model="llama-3.3-70b-versatile",

        messages=[
            {
                "role":"user",
                "content":prompt
            }
        ]
    )


    return response.choices[0].message.content



# UI

st.title("📚 AI Research Paper Chatbot")

question = st.text_input(
    "Ask something about the document"
)


if question:

    with st.spinner("Thinking..."):

        docs = retrieve(question)

        context = "\n\n".join(docs)

        answer = generate_answer(
            question,
            context
        )


    st.subheader("Answer")
    st.write(answer)


    st.subheader("Retrieved Context")

    for doc in docs:
        st.write(doc)