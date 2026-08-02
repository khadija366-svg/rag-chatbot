import faiss
import pickle
import os


FAISS_PATH = "vectorstore/faiss_index.bin"
CHUNKS_PATH = "metadata/chunks.pkl"
DOCUMENTS_PATH = "metadata/documents.pkl"



def load_index():

    if os.path.exists(FAISS_PATH):
        return faiss.read_index(FAISS_PATH)

    return None



def save_index(index):

    faiss.write_index(
        index,
        FAISS_PATH
    )



def load_chunks():

    if os.path.exists(CHUNKS_PATH):

        with open(
            CHUNKS_PATH,
            "rb"
        ) as f:
            return pickle.load(f)

    return []



def save_chunks(chunks):

    with open(
        CHUNKS_PATH,
        "wb"
    ) as f:
        pickle.dump(
            chunks,
            f
        )



def load_documents():

    if os.path.exists(DOCUMENTS_PATH):

        with open(
            DOCUMENTS_PATH,
            "rb"
        ) as f:
            return pickle.load(f)

    return {}



def save_documents(documents):

    with open(
        DOCUMENTS_PATH,
        "wb"
    ) as f:
        pickle.dump(
            documents,
            f
        )