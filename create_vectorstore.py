import faiss
import numpy as np
import os

# Load embeddings
embeddings = np.load("embeddings.npy").astype("float32")

print("Embedding shape:", embeddings.shape)

# Create FAISS index
dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)

# Add embeddings
index.add(embeddings)

print("Total vectors:", index.ntotal)

# Make sure vectorstore exists
os.makedirs("vectorstore", exist_ok=True)

# Save index
faiss.write_index(
    index,
    "vectorstore/faiss_index.bin"
)

print("FAISS index saved successfully!")