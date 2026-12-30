
# 🏦 Axis Bank Credit Card – AI-Powered RAG Chatbot

An AI-powered Retrieval-Augmented Generation (RAG) chatbot that answers questions about Axis Bank Credit Card **Most Important Terms and Conditions (MITC)**.

The application retrieves relevant information from the official MITC PDF and uses a Large Language Model (LLM) to generate clear, context-aware answers with source references.

## 🎯 Problem Statement

Credit card terms and conditions often contain lengthy documents, complex fee structures, and important financial information. Finding specific details manually can be time-consuming.

This project aims to simplify access to credit card information through a conversational AI assistant that allows users to ask questions in natural language.

## ✨ Key Features

- **Document-based Question Answering:** Answers questions using the Axis Bank MITC document.
- **Semantic Search:** Retrieves relevant document chunks using vector embeddings.
- **Table-aware Retrieval:** Supports information extracted from PDF tables, including fees and charges.
- **Context-aware Responses:** Uses retrieved context to generate relevant answers.
- **Source References:** Provides source information and page references where available.
- **Structured Responses:** Categorizes responses as `answered`, `partially_answered`, or `not_found`.
- **Interactive Chat Interface:** Built using Streamlit with an Axis-inspired design.

## 🧠 RAG Architecture

```text
             Axis Bank MITC PDF
                     |
                     v
          Document Text & Table Extraction
                     |
                     v
               Text Chunking
                     |
                     v
             BGE Embeddings
                     |
                     v
                FAISS Index
                     |
                     |
User Question ------+
       |
       v
 Semantic Retrieval
       |
       v
 Relevant Context
       |
       v
    Groq LLM
       |
       v
 Structured Answer
       |
       v
   Streamlit UI
```

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| LLM | Groq API |
| Embedding Model | BAAI/bge-small-en-v1.5 |
| Vector Database | FAISS |
| Framework | LangChain |
| PDF Processing | PyPDFLoader, pdfplumber |
| Application UI | Streamlit |
| RAG Pipeline | LangChain LCEL |

## 📂 Project Structure

```text
rag_credit_card2/
│
├── chunking/
│   ├── semantic_chunking.py
│   ├── table_chunking.py
│   └── combined_chunks.py
│
├── data/
│   └── mitc-credit-cards.pdf
│
├── embeddings/
│   └── embeddings.py
│
├── faiss_index/
│   ├── index.faiss
│   └── index.pkl
│
├── generation/
│   └── llm_generation.py
│
├── retrival/
│   └── retriver.py
│
├── utils/
│   └── metadata.py
│
├── rag_pipeline.py
├── app.py
├── test_pipeline.py
├── .env
├── .gitignore
└── README.md
```

## ⚙️ Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/rag_credit_card2.git
cd rag_credit_card2
```

### 2. Create a virtual environment

```bash
python -m venv rag_axis2
```

Activate it on Windows:

```bash
rag_axis2\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

Replace the placeholder with your Groq API key.

### 5. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## 🔍 Example Questions

Try asking:

- What are the types of Axis Bank credit cards available?
- What are the late payment charges?
- What are the annual fees for different credit cards?
- What are the finance charges applicable to credit cards?
- What are the charges for cash withdrawals?
- What is the interest-free credit period?

## 📌 Current Implementation

- PDF text and table extraction.
- Semantic and table-aware chunking.
- Embedding generation using BGE.
- FAISS vector indexing and similarity search.
- Context retrieval and answer generation using Groq.
- Structured response generation.
- Streamlit chatbot interface.

## 🚀 Future Improvements

- Improve source attribution with precise PDF page references.
- Add support for multiple banking documents.
- Implement hybrid search (semantic + keyword retrieval).
- Add reranking for better retrieval relevance.
- Support document uploads through the UI.
- Add conversation memory for follow-up questions.
- Evaluate retrieval quality and answer faithfulness.

## ⚠️ Disclaimer

This chatbot is an experimental AI application developed for educational and informational purposes. Answers are generated from the provided Axis Bank MITC document and should not be considered financial or legal advice.

Always refer to the latest official Axis Bank documentation for accurate and updated terms and conditions.

---

**Built with Python, LangChain, FAISS, Groq, and Streamlit.**
