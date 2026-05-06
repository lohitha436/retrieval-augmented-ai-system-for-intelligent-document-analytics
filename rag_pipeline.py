from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

# Load the PDF
loader = PyPDFLoader("documents/iomp.pdf")
docs = loader.load()

print("PDF loaded successfully")
print("Total pages:", len(docs))

# Split text into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = splitter.split_documents(docs)

print("Number of chunks created:", len(chunks))

# Create embeddings
model = SentenceTransformer("all-MiniLM-L6-v2")

texts = [chunk.page_content for chunk in chunks]
embeddings = model.encode(texts)

print("Embeddings created successfully")
print("First text chunk:\n")
print(texts[0])