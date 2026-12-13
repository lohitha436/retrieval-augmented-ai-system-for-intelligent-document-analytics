# 📄 Retrieval-Augmented AI System for Intelligent Document Analytics

An AI-powered document analytics application that combines **Retrieval-Augmented Generation (RAG)** with Large Language Models (LLMs) to enable intelligent document question-answering and data analysis.

The system allows users to upload PDF and CSV files, ask questions in natural language, retrieve relevant information, perform data analysis, generate visualizations, and receive AI-powered responses.

## 🚀 Features

### 📑 PDF Document Intelligence
- Upload and process PDF documents.
- Extract text from uploaded documents.
- Split documents into smaller text chunks.
- Generate embeddings using HuggingFace.
- Store and retrieve document embeddings using FAISS.
- Ask natural language questions about uploaded documents.
- Generate context-aware answers using Ollama.

### 📊 CSV Data Analytics
- Upload CSV datasets.
- Query datasets using natural language.
- Retrieve specific records and perform calculations.
- Calculate averages, maximum and minimum values.
- Generate interactive data visualizations:
  - Bar Charts
  - Line Charts
  - Histograms
  - Scatter Plots
  - Pie Charts

### 🤖 AI Integration
- Ollama-powered local language models.
- Context-based answer generation.
- Retrieval-based information processing.
- Separate processing workflows for PDF and CSV queries.

### 🔊 Audio Responses
- Convert AI-generated answers into speech using Google Text-to-Speech (gTTS).
- Audio response playback.
- Audio mute/unmute functionality.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive user interface |
| LangChain | RAG pipeline and LLM integration |
| FAISS | Vector similarity search |
| HuggingFace | Text embeddings |
| Ollama | Local language models |
| PyPDF | PDF text extraction |
| Pandas | CSV data processing |
| Matplotlib | Data visualization |
| gTTS | Text-to-speech conversion |

## ⚙️ System Architecture

```text
             USER
               |
       Upload PDF / CSV
               |
        Document Selection
          /          \
        PDF          CSV
         |             |
   Text Extraction  Data Processing
         |             |
    Text Chunking   Pandas Analysis
         |
    Embeddings
         |
    FAISS Vector Store
         |
   Relevant Information
         |
    Ollama LLM
         |
   AI Generated Answer
         |
    Audio Response
```

## 📂 Project Structure

```text
retrieval-augmented-ai-system/
│
├── documents/          # PDF documents
├── vector_db/          # Vector database storage
├── CODES/              # Supporting code files
│
├── rag_pipeline.py     # PDF processing and embeddings
├── vector_store.py     # FAISS vector database
├── ask_pdf.py          # PDF question-answering
├── streamlit_app.py    # Main interactive application
├── streamlit_app1.py   # Additional application version
├── app.py              # Application script
│
├── requirements.txt    # Python dependencies
└── README.md
```

## 💻 Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/lohitha436/retrieval-augmented-ai-system-for-intelligent-document-analytics.git

cd retrieval-augmented-ai-system-for-intelligent-document-analytics
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows**
```bash
venv\Scripts\activate
```

**Linux / macOS**
```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Install Ollama

Download and install Ollama:

https://ollama.com/

Pull the required language models:

```bash
ollama pull gemma:2b
ollama pull llama3
```

Ensure Ollama is running before launching the application.

### 5. Run the Application

```bash
streamlit run streamlit_app.py
```

Open the local URL displayed in the terminal to access the application.

## 🎯 Applications

- Academic research and document analysis.
- Intelligent PDF question-answering.
- Business document querying.
- Automated CSV data analysis.
- Data visualization and insights.
- AI-powered information retrieval.

## 🔮 Future Enhancements

- Support for additional document formats.
- Improved retrieval accuracy.
- Persistent conversation history.
- Source citations for generated answers.
- Advanced multi-document search.
- Enhanced data analytics capabilities.

## 👥 Project Contributors

Developed collaboratively as a team project.

## 📜 License

This project is developed for educational and research purposes.

---

⭐ If you find this project interesting, consider giving the repository a star!
