# 📚 PDF Research Paper Chatbot (RAG)

A Retrieval-Augmented Generation (RAG) chatbot built with Streamlit that allows users to upload research papers in PDF format and ask questions about their contents using an LLM.

The chatbot extracts text from uploaded PDFs, creates embeddings, stores them in a FAISS vector database, retrieves the most relevant chunks for a user query, and generates answers using the Groq API.

---

## ✨ Features

- Upload PDF research papers
- Automatic text extraction using pdfplumber
- Recursive text chunking
- SentenceTransformer embeddings
- FAISS vector database for semantic search
- Retrieval-Augmented Generation (RAG)
- Answers generated with Groq Llama 3.3 70B
- Displays retrieved source pages
- Prevents duplicate PDF uploads
- Modular project architecture

---

## 🛠 Tech Stack

- Python
- Streamlit
- FAISS
- Sentence Transformers
- LangChain Text Splitters
- pdfplumber
- Groq API
- python-dotenv

---

## 📂 Project Structure

```
rag-chatbot/
│
├── app.py
├── services/
│   ├── embeddings.py
│   ├── generator.py
│   ├── ingestion.py
│   └── retriever.py
│
├── utils/
│   └── storage.py
│
├── metadata/
├── vectorstore/
├── .env
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

Clone the repository

```bash
git clone <repository-url>
cd rag-chatbot
```

Create a virtual environment

```bash
python -m venv .venv
```

Activate it

Windows

```bash
.venv\Scripts\activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

## 🔑 Environment Variables

Create a `.env` file in the project root.

```
GROQ_API_KEY=your_api_key_here
```

---

## ▶️ Run the Application

```bash
streamlit run app.py
```

---

## 🚀 How It Works

1. Upload a PDF.
2. Extract text from every page.
3. Split text into chunks.
4. Generate embeddings.
5. Store embeddings in a FAISS index.
6. Ask questions.
7. Retrieve relevant chunks.
8. Generate an answer using the retrieved context.

---

## 📌 Notes

- The `metadata/` and `vectorstore/` folders are generated automatically after uploading PDFs.
- These generated files are excluded from Git using `.gitignore`.
- Upload at least one PDF before asking questions.

---

## 🔮 Future Improvements

- Support multiple uploaded PDFs simultaneously
- Chat history
- Hybrid search (keyword + vector)
- Citation highlighting
- Streaming responses
- Docker deployment

---

## 👩‍💻 Author

**Khadija Tul Kubra**

Software Engineering Student

Interested in AI Engineering, Retrieval-Augmented Generation (RAG), and Generative AI.