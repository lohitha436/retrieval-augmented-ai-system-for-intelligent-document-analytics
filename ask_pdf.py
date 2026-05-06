from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
import ollama

# Load embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Load vector database
vectorstore = FAISS.load_local("vector_db", embeddings, allow_dangerous_deserialization=True)

print("PDF Knowledge Base Loaded!")

while True:
    query = input("\nAsk a question (or type exit): ")

    if query.lower() == "exit":
        break

    # 1. Search for the best 3 chunks
    docs = vectorstore.similarity_search(query, k=3)
    context = "\n---\n".join([doc.page_content for doc in docs])

    # 2. Use a Structured Message (This is how ChatGPT does it)
    messages = [
        {
            "role": "system", 
            "content": "You are a helpful assistant. Use the provided context to answer the user's question. If the answer isn't in the context, say you don't know. Provide a clear, detailed summary if asked."
        },
        {
            "role": "user", 
            "content": f"Context:\n{context}\n\nQuestion: {query}"
        }
    ]

    # 3. Add 'options' to stop the crash
    try:
        response = ollama.chat(
            model="gemma3:4b",
            messages=messages,
            options={
                "num_ctx": 4096,  # Limits memory usage to prevent crashes
                "temperature": 0.2 # Makes it more accurate/less random
            }
        )
        print("\nAI Answer:\n")
        print(response["message"]["content"])
    except Exception as e:
        print(f"Ollama error: {e}. Try restarting the Ollama app.")

    prompt = f"""
Answer the question based only on the context below.

Context:
{context}

Question:
{query}
"""

    response = ollama.chat(
        model="gemma3:4b",
        messages=[{"role": "user", "content": prompt}]
    )

    print("\nAI Answer:\n")
    print(response["message"]["content"])