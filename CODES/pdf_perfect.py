import streamlit as st
import tempfile
import pandas as pd
from gtts import gTTS
import base64

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM

# ---------------- UI ----------------
st.set_page_config(page_title="AI Document Chatbot", layout="wide")

# ✅ Red Title (only this styling added)
st.markdown(
    "<h1 style='text-align:center; color:#e5322d;'>📄 AI Document Chatbot</h1>",
    unsafe_allow_html=True
)

# ---------------- SESSION ----------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "db" not in st.session_state:
    st.session_state.db = None
if "df" not in st.session_state:
    st.session_state.df = None
if "mute" not in st.session_state:
    st.session_state.mute = False

# ---------------- AUDIO ----------------
def generate_audio(text, idx):
    file = f"audio_{idx}.mp3"
    tts = gTTS(text=text, lang='en')
    tts.save(file)
    return file

def play_audio(file):
    with open(file, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    st.markdown(f"""
    <audio autoplay>
    <source src="data:audio/mp3;base64,{b64}">
    </audio>
    """, unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.markdown("## 🛠️ AI Toolbox")
    st.divider()

    # 📄 Document Analysis
    st.markdown("#### 📄 Document Analysis")
    st.caption("Upload PDFs for deep text search & chat")
    pdf_files = st.file_uploader("Drop PDFs here", type="pdf", accept_multiple_files=True)

    if st.session_state.db:
        st.success("Ready to Answer your queries.")

    st.divider()

    # 📊 Data Insights
    st.markdown("#### 📊 Data Insights")
    st.caption("Upload CSVs for graphs & calculations")
    csv_file = st.file_uploader("Drop CSV here", type="csv")

    if st.session_state.df is not None:
        st.info("✅ Dataset Loaded")

    st.divider()

    # Clear
    if st.button("🗑️ Clear Workspace"):
        st.session_state.clear()
        st.rerun()

# ---------------- PDF PROCESS ----------------
@st.cache_resource
def process_pdf(files):
    docs = []
    for f in files:
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp.write(f.read())
            loader = PyPDFLoader(tmp.name)
            docs.extend(loader.load())

    splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=200)
    chunks = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    return FAISS.from_documents(chunks, embeddings)

if pdf_files:
    st.session_state.db = process_pdf(pdf_files)
    st.success("PDF ready")

# ---------------- CSV PROCESS ----------------
if csv_file:
    df = pd.read_csv(csv_file)
    st.session_state.df = df
    st.dataframe(df.head())

# ---------------- CHAT HISTORY ----------------
for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        if msg["type"] == "table":
            st.dataframe(msg["content"])
        else:
            st.write(msg["content"])

# ---------------- INPUT ----------------
prompt = st.chat_input("Ask something...")

if prompt:
    st.chat_message("user").write(prompt)
    prompt_lower = prompt.lower()

    response = None
    response_type = "text"

    # ================= CSV =================
    if st.session_state.df is not None and "pdf" not in prompt_lower:

        df = st.session_state.df.copy()
        df.columns = [c.strip().lower() for c in df.columns]

        try:
            gender_col = next((c for c in df.columns if "gender" in c), None)
            dept_col = next((c for c in df.columns if "department" in c), None)
            perf_col = next((c for c in df.columns if "performance" in c), None)

            if "performance" in prompt_lower and "gender" in prompt_lower:
                if gender_col and perf_col:
                    result = df.groupby(gender_col)[perf_col].mean()
                    response = f"{result.idxmax()} has higher performance ({result.max():.2f})"
                else:
                    response = "Required columns not found."

            elif "department" in prompt_lower or "table" in prompt_lower:
                if dept_col:
                    values = df[dept_col].astype(str).str.lower().unique()
                    keyword = next((v for v in values if v in prompt_lower), None)

                    if keyword:
                        result = df[df[dept_col].str.lower() == keyword]
                        response = result
                        response_type = "table"
                    else:
                        response = f"Available departments: {list(values)}"
                else:
                    response = "Department column not found."

            else:
                response = "Try asking about performance, gender, or department."

        except Exception as e:
            response = f"Error: {str(e)}"

    # ================= PDF =================
    elif st.session_state.db:

        if any(str(i) in prompt for i in range(1, 10)):
            prompt += "\nAnswer all questions with proper numbering."

        docs = st.session_state.db.similarity_search(prompt, k=12)
        context = "\n\n".join([d.page_content for d in docs])

        llm = OllamaLLM(model="gemma:2b")

        response = llm.invoke(f"""
You are an expert academic assistant.

RULES:
- Understand the question deeply
- You CAN infer from skills, experience, and content
- Do NOT rely on exact wording
- If multiple questions → answer ALL with numbering
- Give clear, structured answers

Context:
{context}

Question:
{prompt}

Answer:
""")

        if "not found" in response.lower() or len(response.strip()) < 30:
            docs = st.session_state.db.similarity_search("", k=20)
            context = "\n\n".join([d.page_content for d in docs])

            response = llm.invoke(f"""
Answer properly using full document.

- Maintain structure
- Do not skip points
- Answer clearly

Context:
{context}

Question:
{prompt}

Answer:
""")

    else:
        response = "Upload PDF or CSV first."

    # ---------------- AUDIO ----------------
    audio = generate_audio(str(response), len(st.session_state.messages))

    st.session_state.messages.append({
        "role": "assistant",
        "content": response,
        "type": response_type,
        "audio": audio
    })

    with st.chat_message("assistant"):
        if response_type == "table":
            st.dataframe(response)
        else:
            st.write(response)

        if st.button("🔊 / 🔇", key=len(st.session_state.messages)):
            st.session_state.mute = not st.session_state.mute

        if not st.session_state.mute:
            play_audio(audio)