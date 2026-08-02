import pdfplumber
import faiss
from langchain_text_splitters import RecursiveCharacterTextSplitter
from services.embeddings import embedding_model
from utils.storage import (
    load_index,
    save_index,
    load_chunks,
    save_chunks,
    load_documents,
    save_documents
)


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


def ingest_pdf(uploaded_file, file_hash):

    documents = load_documents()
    chunks = load_chunks()
    index = load_index()

    try:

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


        total_text = "\n".join(
            item["text"]
            for item in page_texts
        )


        if len(total_text.strip()) < 100:

            return False, "PDF does not contain enough readable text."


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


        chunk_texts = [
            item["text"]
            for item in chunks_with_metadata
        ]


        embeddings = embedding_model.encode(
            chunk_texts,
            convert_to_numpy=True,
            show_progress_bar=False
        ).astype("float32")
        if index is None:

            dimension = embeddings.shape[1]

            index = faiss.IndexFlatL2(dimension)


        index.add(embeddings)

        save_index(index)


        chunks.extend(chunks_with_metadata)

        save_chunks(chunks)


        documents[file_hash] = uploaded_file.name

        save_documents(documents)


        return True, f"Added {len(chunks_with_metadata)} chunks"


    except Exception as e:

        return False, str(e)