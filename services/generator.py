from groq import Groq
import os
from dotenv import load_dotenv

load_dotenv(".env")

client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)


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
                "content": prompt,
            }
        ],
    )

    return response.choices[0].message.content