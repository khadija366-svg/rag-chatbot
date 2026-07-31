from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import pdfplumber
import re
import numpy as np
import pickle


# Path of PDF
pdf_path = "data/How artificial intelligence is transforming the world _ Brookings.pdf"

# -------------------------
# Extract text
# -------------------------
text = ""

with pdfplumber.open(pdf_path) as pdf:
    for page in pdf.pages:
        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"

# Preview extracted text
print("Raw Text Preview:\n")
print(text[:500])


# -------------------------
# Clean text
# -------------------------
def clean_text(text):

    # Remove extra spaces and tabs
    text = re.sub(r"[ \t]+", " ", text)

    # Remove multiple blank lines
    text = re.sub(r"\n\s*\n+", "\n\n", text)

    return text.strip()


text = clean_text(text)

print("\nCleaned Text Preview:\n")
print(text[:500])


# -------------------------
# Chunk text
# -------------------------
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

chunks = splitter.split_text(text)

print(f"\nTotal Chunks: {len(chunks)}")


# -------------------------
# Preview first chunks
# -------------------------
for i, chunk in enumerate(chunks[:3]):
    print(f"\nChunk {i+1}")
    print(f"Length: {len(chunk)} characters")
    print(chunk[:200])
print("\nLoading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")
print("Model loading...")
print("Creating embeddings...")
embeddings = model.encode(
    chunks,
    convert_to_numpy=True,
    show_progress_bar=True
)
print("Embeddings created")
print(f"\nTotal chunks: {len(chunks)}")
print(f"Total embeddings: {len(embeddings)}")
print(f"Embedding shape: {embeddings.shape}")
print(f"Length of one embedding: {len(embeddings[0])}")
np.save("embeddings.npy", embeddings)

# Save chunks
with open("chunks.pkl", "wb") as f:
    pickle.dump(chunks, f)

print("Embeddings and chunks saved successfully")