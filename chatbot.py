import faiss
import pickle
from sentence_transformers import SentenceTransformer
from groq import Groq
from dotenv import load_dotenv
import os


# Load env
load_dotenv()
# Load FAISS index
index = faiss.read_index(
    "vectorstore/faiss_index.bin"
)

print("FAISS loaded")
# Load chunks
with open("chunks.pkl", "rb") as f:
    chunks = pickle.load(f)

print("Chunks loaded:", len(chunks))
# Load embedding model
embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

print("Embedding model loaded")
# Groq client
client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)
# Retrieval function
def retrieve(query, top_k=3):

    query_embedding = embedding_model.encode(
        [query],
        convert_to_numpy=True
    ).astype("float32")


    distances, indices = index.search(
        query_embedding,
        top_k
    )


    results = []

    for idx in indices[0]:
        results.append(chunks[idx])

    return results

# Generate answer
def generate_answer(context, question):

    prompt = f"""
You are an AI assistant.
Answer only from the given context.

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
        ],
        temperature=0.2
    )


    return response.choices[0].message.content


print("\nRAG Chatbot Ready!")
print("Type exit to stop\n")


while True:

    question = input("You: ")

    if question.lower() == "exit":
        break


    retrieved_chunks = retrieve(question)


    context = "\n\n".join(retrieved_chunks)


    answer = generate_answer(
        context,
        question
    )


    print("\nBot:")
    print(answer)
    print("\n--------------------")