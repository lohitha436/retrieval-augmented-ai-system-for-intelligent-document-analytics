from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
# Load PDF
loader = PyPDFLoader("documents/iomp.pdf")
documents = loader.load()

print("PDF loaded successfully")

# Split text into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100,
    separators=["\n\n", "\n", ".", " "] # This ensures it cuts at sentences, not mid-word
)

docs = text_splitter.split_documents(documents)

print("Chunks created:", len(docs))

# Create embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Create vector store
vectorstore = FAISS.from_documents(docs, embeddings)

# Save vector database
vectorstore.save_local("vector_db")

print("Vector database created and saved!")