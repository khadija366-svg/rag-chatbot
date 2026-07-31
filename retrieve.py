import faiss
import numpy as np
import pickle
from sentence_transformers import SentenceTransformer
index = faiss.read_index(
    "vectorstore/faiss_index.bin"
)
print("FAISS index loaded")
print("Total vectors:", index.ntotal)
with open("chunks.pkl", "rb") as f:
    chunks = pickle.load(f)

print("Chunks loaded:", len(chunks))
model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

print("Embedding model loaded")
def retrieve(query, top_k=3):
    query_embedding = model.encode(
        [query],
        convert_to_numpy=True
    )
    query_embedding = query_embedding.astype("float32")
    distances, indices = index.search(
        query_embedding,
        top_k
    )
    results = []
    for i in indices[0]:
        results.append(chunks[i])

    return results
question = "What is artificial intelligence?"

results = retrieve(question)


print("\nRetrieved chunks:\n")

for i, chunk in enumerate(results):
    print("---------------------")
    print("Chunk", i+1)
    print(chunk[:500])