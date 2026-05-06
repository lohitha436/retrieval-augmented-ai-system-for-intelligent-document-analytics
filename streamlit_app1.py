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

        # ================= VISUALIZATION =================
        if any(word in prompt_lower for word in ["plot", "graph", "chart", "visualize", "hist", "histogram"]):
            import matplotlib.pyplot as plt

            numeric_cols = df.select_dtypes(include=['number']).columns
            categorical_cols = df.select_dtypes(include=['object']).columns

            if "bar" in prompt_lower:
                # Find columns mentioned in prompt dynamically
                cols = [c for c in df.columns if c in prompt_lower]

                if len(cols) >= 2:
                    col1, col2 = cols[0], cols[1]
                    cat = col1 if col1 in categorical_cols else col2
                    num = col2 if col1 in categorical_cols else col1

                    df[num] = pd.to_numeric(df[num], errors='coerce')
                    grouped = df.groupby(cat)[num].mean()
                    st.bar_chart(grouped)

                    response = f"📊 Bar Chart: {cat} vs avg {num}\n- Highest: {grouped.idxmax()} ({grouped.max():.2f})\n- Lowest: {grouped.idxmin()} ({grouped.min():.2f})"

                elif len(categorical_cols) > 0 and len(numeric_cols) > 0:
                    # Auto-pick columns if not mentioned
                    cat, num = categorical_cols[0], numeric_cols[0]
                    grouped = df.groupby(cat)[num].mean()
                    st.bar_chart(grouped)
                    response = f"📊 Auto Bar Chart: {cat} vs avg {num}"
                else:
                    response = "No suitable columns found for bar chart."
            elif "line" in prompt_lower:
                cols = [c for c in numeric_cols if c in prompt_lower] or list(numeric_cols)
                st.line_chart(df[cols])

                response = f"""
                📈 Line Chart

                Columns: {', '.join(cols)}

                🔍 Observation:
                Shows trend of values across index.
                """

            elif "hist" in prompt_lower:
                col_match = [c for c in numeric_cols if c in prompt_lower]
                col = col_match[0] if col_match else numeric_cols[0]
                fig, ax = plt.subplots()
                ax.hist(df[col].dropna(), bins=20)
                st.pyplot(fig)

                response = f"📊 Histogram for {col} — Range: {df[col].min()} to {df[col].max()}"

            elif "scatter" in prompt_lower:
                cols = [c for c in numeric_cols if c in prompt_lower]
                x, y = (cols[0], cols[1]) if len(cols) >= 2 else (numeric_cols[0], numeric_cols[1])
                fig, ax = plt.subplots()
                df.plot.scatter(x=x, y=y, ax=ax)
                st.pyplot(fig)
                response = f"📊 Scatter: {x} vs {y} | Correlation: {df[x].corr(df[y]):.2f}"

            elif "pie" in prompt_lower:
                col_match = [c for c in categorical_cols if c in prompt_lower]
                col = col_match[0] if col_match else categorical_cols[0]
                fig, ax = plt.subplots()
                df[col].value_counts().plot.pie(autopct='%1.1f%%', ax=ax)
                st.pyplot(fig)
                response = f"🥧 Pie Chart for {col}"
            else:
                response = "Please specify chart type: bar, line, histogram, scatter, or pie."

            response_type = "text"    
        else:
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

                # 🔹 COMPLEX QUERY: gender of max salary
                elif "gender" in prompt_lower and ("max" in prompt_lower or "highest" in prompt_lower):
                    gender_col = next((c for c in df.columns if "gender" in c), None)
                    salary_col = next((c for c in df.columns if "salary" in c), None)

                    if gender_col and salary_col:
                        df[salary_col] = pd.to_numeric(df[salary_col], errors='coerce')
                        max_row = df.loc[df[salary_col].idxmax()]
                        response = f"Gender of highest salary person is {max_row[gender_col]}"
                    else:
                        response = "Required columns not found."        
                elif "average" in prompt_lower or "mean" in prompt_lower or "avg" in prompt_lower:
                    col = next((c for c in df.columns if c in prompt_lower), None)

                    if col:
                        df[col] = pd.to_numeric(df[col], errors='coerce')
                        response = f"Average of {col} is {df[col].mean():.2f}"
                    else:
                        response = "Please mention a valid column"

                elif "max" in prompt_lower or "highest" in prompt_lower:
                    col = next((c for c in df.columns if c in prompt_lower), None)

                    if col:
                        df[col] = pd.to_numeric(df[col], errors='coerce')
                        response = f"Maximum of {col} is {df[col].max()}"
                    else:
                        response = "Please mention a valid column"

                elif "min" in prompt_lower or "lowest" in prompt_lower:
                    col = next((c for c in df.columns if c in prompt_lower), None)

                    if col:
                        df[col] = pd.to_numeric(df[col], errors='coerce')
                        response = f"Minimum of {col} is {df[col].min()}"
                    else:
                        response = "Please mention a valid column"
                else:
                    from langchain_experimental.agents import create_pandas_dataframe_agent

                    llm_csv = OllamaLLM(model="llama3", temperature=0)

                    agent = create_pandas_dataframe_agent(
                        llm_csv,
                        df,
                        verbose=True,
                        allow_dangerous_code=True,
                        handle_parsing_errors=True
                    )

                    response = agent.run(prompt)
                    response_type = "text"
            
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