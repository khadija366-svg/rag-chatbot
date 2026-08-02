import streamlit as st
import hashlib

from services.generator import generate_answer
from services.retriever import retrieve
from services.ingestion import ingest_pdf

from utils.storage import (
    load_documents,
    load_chunks,
    load_index
)


# -----------------------------
# Session State
# -----------------------------

if "uploaded_hash" not in st.session_state:
    st.session_state.uploaded_hash = None


# -----------------------------
# Load stored documents
# -----------------------------

documents = load_documents()


# -----------------------------
# Streamlit UI
# -----------------------------

st.title("📚 AI Research Paper Chatbot")


# -----------------------------
# PDF Upload Section
# -----------------------------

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



    documents = load_documents()



    # Already uploaded in current session

    if st.session_state.uploaded_hash == file_hash:

        pass



    # Already exists in storage

    elif file_hash in documents:


        st.session_state.uploaded_hash = file_hash


        st.info(
            "📄 PDF already processed. You can ask questions."
        )



    # New PDF

    else:


        success, message = ingest_pdf(
            uploaded_file,
            file_hash
        )


        if success:


            st.session_state.uploaded_hash = file_hash


            st.success(
                message
            )


        else:


            st.error(
                message
            )



# -----------------------------
# Question Section
# -----------------------------

question = st.text_input(
    "Ask something about the document"
)



# -----------------------------
# RAG Pipeline
# -----------------------------

if question:


    with st.spinner(
        "Thinking..."
    ):


        # Load latest FAISS index and chunks

        index = load_index()

        chunks = load_chunks()



        if index is None:


            st.warning(
                "Please upload a PDF first."
            )

            st.stop()



        # Retrieve relevant chunks

        docs = retrieve(
            question,
            index,
            chunks
        )



        context = "\n\n".join(
            doc["text"]
            for doc in docs
        )



        # Generate answer

        answer = generate_answer(
            question,
            context
        )



    # -----------------------------
    # Display Answer
    # -----------------------------

    st.subheader(
        "Answer"
    )


    st.write(
        answer
    )



    # -----------------------------
    # Display Sources
    # -----------------------------

    st.subheader(
        "Sources"
    )


    for i, doc in enumerate(
        docs,
        start=1
    ):


        st.markdown(
            f"""
            **{i}. {doc['source']} (Page {doc['page']})**

            Distance Score: {doc['score']:.4f}
            """
        )


        with st.expander(
            "View Retrieved Text"
        ):


            st.write(
                doc["text"]
            )

