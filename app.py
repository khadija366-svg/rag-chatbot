import streamlit as st
import faiss
import pickle
import numpy as np
import pdfplumber
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from groq import Groq
import os
from dotenv import load_dotenv
import hashlib


env_loaded = load_dotenv(".env")


# Metadata storage
os.makedirs("metadata", exist_ok=True)

metadata_path = "metadata/documents.pkl"

if os.path.exists(metadata_path):

    with open(metadata_path, "rb") as f:
        documents = pickle.load(f)

else:

    documents = {}


# Text chunking
splitter = RecursiveCharacterTextSplitter(
    chunk_size=700,
    chunk_overlap=100,
    separators=[
        "\n\n",
        "\n",
        ". ",
        "? ",
        "! ",
        " ",
        ""
    ]
)


# Load FAISS
index = faiss.read_index(
    "vectorstore/faiss_index.bin"
)


# Load chunks
with open("chunks.pkl", "rb") as f:
    chunks = pickle.load(f)


# Convert old string chunks to metadata format
if chunks and isinstance(chunks[0], str):

    chunks = [
        {
            "text": chunk,
            "page": None,
            "source": "Original PDF",
            "file_hash": None
        }
        for chunk in chunks
    ]
    # Save converted chunks
    with open("chunks.pkl", "wb") as f:
        pickle.dump(chunks, f)


# Load embedding model
embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# Groq client
client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

print(os.getenv("GROQ_API_KEY"))


def retrieve(query, top_k=8):

    query_embedding = embedding_model.encode(
        [query]
    ).astype("float32")

    distances, indices = index.search(
        query_embedding,
        top_k
    )

    results = []

    for score, idx in zip(distances[0], indices[0]):

        if idx != -1 and idx < len(chunks):

            chunk = chunks[idx].copy()

            chunk["score"] = float(score)

            results.append(chunk)

    return results


def generate_answer(question, context):

    prompt = f"""
You are an AI research assistant.

Use ONLY the information provided in the context below.

Instructions:
- Answer only from the provided context.
- Do not make up facts.
- If the answer is not available in the context, reply:
  "I couldn't find this information in the uploaded documents."
- Keep the answer clear and concise.
- If the context contains multiple relevant points, summarize them.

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
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response.choices[0].message.content


# UI
st.title("📚 AI Research Paper Chatbot")

uploaded_file = st.file_uploader(
    "Upload a PDF",
    type=["pdf"]
)


if uploaded_file is not None:

    st.write(
        "📄 File:",
        uploaded_file.name
    )

    file_size = uploaded_file.size / (1024 * 1024)

    st.write(
        f"📦 Size: {file_size:.2f} MB"
    )

    file_bytes = uploaded_file.getvalue()

    file_hash = hashlib.sha256(
        file_bytes
    ).hexdigest()


    if file_hash in documents:

        st.warning(
            "⚠️ This PDF has already been uploaded."
        )

    else:

        try:

            # Open uploaded PDF using pdfplumber
            with pdfplumber.open(uploaded_file) as pdf:

                page_texts = []

                for page_number, page in enumerate(
                    pdf.pages,
                    start=1
                ):

                    page_text = page.extract_text()

                    if page_text:

                        page_texts.append(
                            {
                                "text": page_text,
                                "page": page_number
                            }
                        )


            # Create chunks while preserving page metadata
            chunks_with_metadata = []

            for item in page_texts:

                page_chunks = splitter.split_text(
                    item["text"]
                )

                for chunk in page_chunks:

                    chunks_with_metadata.append(
                        {
                            "text": chunk,
                            "page": item["page"],
                            "source": uploaded_file.name,
                            "file_hash": file_hash
                        }
                    )


            # Combine page text for validation
            total_text = "\n".join(
                item["text"]
                for item in page_texts
            )


            # Check if enough text was extracted
            if len(total_text.strip()) < 100:

                st.error(
                    "❌ This PDF does not contain enough readable text."
                )

            else:

                st.success(
                    "✅ PDF uploaded successfully."
                )

                


                # Get text from each chunk
                chunk_texts = [
                    item["text"]
                    for item in chunks_with_metadata
                ]


                # Create embeddings
                new_embeddings = embedding_model.encode(
                    chunk_texts,
                    convert_to_numpy=True,
                    show_progress_bar=False
                ).astype("float32")


                

                # Add new embeddings to FAISS
                index.add(new_embeddings)

                # Save updated FAISS index
                faiss.write_index(
                    index,
                    "vectorstore/faiss_index.bin"
                )

                
                # Add new chunks to existing chunks
                chunks.extend(chunks_with_metadata)

                # Save updated chunks
                with open("chunks.pkl", "wb") as f:
                    pickle.dump(chunks, f)

                
                # Save document hash
                documents[file_hash] = uploaded_file.name

                with open(metadata_path, "wb") as f:

                    pickle.dump(
                        documents,
                        f
                    )


        except Exception as e:

            st.error(
                f"❌ Could not read this PDF: {e}"
            )


question = st.text_input(
    "Ask something about the document"
)


if question:

    with st.spinner("Thinking..."):

        docs = retrieve(question)

        context = "\n\n".join(
            doc["text"]
            for doc in docs
        )

        answer = generate_answer(
            question,
            context
        )


    st.subheader("Answer")

    st.write(answer)


    st.subheader("Sources")

    for i, doc in enumerate(docs, start=1):

        st.markdown(
            f"""
        **{i}. {doc['source']} (Page {doc['page']})**

        Similarity Score: {doc['score']:.4f}
       """
       )

        with st.expander("View Retrieved Text"):

            st.write(doc["text"])