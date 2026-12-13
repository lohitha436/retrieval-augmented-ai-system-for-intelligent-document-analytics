# Retrieval-Augmented AI System for Intelligent Document Analytics

An AI-powered document question-answering system that uses **Retrieval-Augmented Generation (RAG)** to provide accurate, context-aware answers from user-uploaded documents.

## Overview

The Retrieval-Augmented AI System allows users to upload PDF and CSV files and interact with their content through natural language queries.

Instead of relying entirely on the language model's pre-trained knowledge, the system retrieves relevant information from uploaded documents and uses it as context to generate meaningful responses.

The project integrates **Ollama** for locally running Large Language Models (LLMs), enabling private and efficient AI-powered document analysis.

## Key Features

- **PDF Upload:** Upload and analyze PDF documents.
- **CSV Upload:** Process structured data from CSV files.
- **Intelligent Retrieval:** Retrieve relevant information based on user queries.
- **Context-Aware Responses:** Generate answers using retrieved document content.
- **Local LLM Integration:** Use Ollama to run language models locally.
- **Document-Based Q&A:** Ask questions and receive answers grounded in uploaded content.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| AI Architecture | Retrieval-Augmented Generation (RAG) |
| LLM Runtime | Ollama |
| Document Processing | PDF and CSV Processing |
| Interface | Streamlit (planned) |

## How It Works

1. **Upload:** User uploads PDF or CSV documents.
2. **Processing:** Extract and process the document content.
3. **Chunking:** Divide content into smaller, manageable sections.
4. **Retrieval:** Identify relevant content based on the user's query.
5. **Generation:** Pass retrieved context to the Ollama-powered LLM.
6. **Response:** Generate a context-aware answer for the user.

## System Architecture

```text
       User
        |
        v
  Upload PDF / CSV
        |
        v
  Document Processing
        |
        v
    Text Chunking
        |
        v
  Embedding & Indexing
        |
        v
   Vector Retrieval
        |
   User Query
        |
        v
 Retrieve Relevant Context
        |
        v
    Ollama LLM
        |
        v
  Contextual Answer
```

## Installation & Setup

### Prerequisites
- Python 3.x
- Ollama
- Git

### 1. Clone the Repository

```bash
git clone <your-repository-url>
cd <repository-folder>
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Install and Run Ollama

Download Ollama from:

https://ollama.com/

Pull a supported language model:

```bash
ollama pull llama3
```

### 4. Run the Application

```bash
streamlit run app.py
```

## Future Enhancements

- Support for additional document formats.
- Conversation history and multi-turn Q&A.
- Source citations for generated answers.
- Improved retrieval accuracy.
- Multi-document search and comparison.

## Use Cases

- Academic document analysis.
- Research paper summarization.
- Business document querying.
- Structured CSV data analysis.
- Knowledge extraction from large documents.

## License

This project is intended for educational and research purposes.

---

**Built with Python, RAG, and Ollama.**
