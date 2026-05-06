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
        df = df.apply(lambda col: col.str.strip().str.lower() if col.dtype == "object" else col)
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
                df_query = st.session_state.df.copy()
                df_query.columns = [c.strip().lower() for c in df_query.columns]

                if any(word in prompt_lower for word in ["average", "mean", "avg", "highest", "max", "lowest", "min"]):

                    df_filtered = df_query.copy()

                    # -------- Step 1: Apply filtering --------
                    for col in df_query.select_dtypes(include='object').columns:
                        matched_vals = [val for val in df_query[col].unique() if str(val).lower() in prompt_lower]

                        if len(matched_vals) == 1:
                            df_filtered = df_filtered[df_filtered[col] == matched_vals[0]]

                    # -------- Step 2: Detect column --------
                    # Detect numeric column first (for aggregation)
                    numeric_cols = df_query.select_dtypes(include=['number']).columns

                    col = next((c for c in numeric_cols if c in prompt_lower), None)

                    # fallback if not explicitly mentioned
                    if col is None and len(numeric_cols) > 0:
                        col = numeric_cols[0]

                    if col is None:
                        response = "Column not found."

                    else:
                        df_filtered[col] = pd.to_numeric(df_filtered[col], errors='coerce')

                        if df_filtered.empty:
                            response = "No matching data after applying filter."

                        elif "average" in prompt_lower or "mean" in prompt_lower or "avg" in prompt_lower:
                            response = f"Average {col} = {df_filtered[col].mean():.2f}"

                        elif "highest" in prompt_lower or "max" in prompt_lower:
                            max_val = df_filtered[col].max()
                            row = df_filtered[df_filtered[col] == max_val].iloc[0]
                            response = f"Highest {col} = {max_val}\nDetails:\n{row.to_dict()}"

                        elif "lowest" in prompt_lower or "min" in prompt_lower:
                            min_val = df_filtered[col].min()
                            result_rows = df_filtered[df_filtered[col] == min_val]

                            if not result_rows.empty:
                                row = result_rows.iloc[0]
                                response = f"Lowest {col} = {min_val}\nDetails:\n{row.to_dict()}"
                            else:
                                response = f"Lowest {col} = {min_val} (no matching row details found)"
                            response = f"Lowest {col} = {min_val}\nDetails:\n{row.to_dict()}"
                # ✅ NEW: Filter/fetch rows where column = value
                elif any(word in prompt_lower for word in ["fetch", "show", "get", "display", "data", "filter", "related", "belonging", "details"]):
                    matched_col = None
                    matched_val = None

                    # Loop through each categorical column and check if any of its values appear in the prompt
                    for col in df_query.select_dtypes(include='object').columns:
                        for val in df_query[col].unique():
                            if str(val).lower() in prompt_lower:
                                matched_col = col
                                matched_val = val
                                break
                        if matched_col:
                            break

                    if matched_col and matched_val:
                        result = df_query[df_query[matched_col] == matched_val]
                        if not result.empty:
                            response = result
                            response_type = "table"
                        else:
                            response = f"No data found for '{matched_val}' in '{matched_col}'."
                    else:
                        # Could not detect column/value — fall to LLM agent
                        from langchain_experimental.agents import create_pandas_dataframe_agent

                        col_info = f"""
                Columns: {list(df.columns)}
                Dtypes:
                {df.dtypes.to_string()}
                Sample unique values per column:
                {df.apply(lambda c: c.unique()[:5] if c.dtype == 'object' else '').to_string()}
                """
                        enriched_prompt = f"""
                You are a data analyst. Answer ONLY the user's question using the dataframe.
                Do NOT answer anything else or make up context.

                {col_info}

                Question: {prompt}

                Rules:
                - Answer directly and concisely
                - Show the final value/result only
                - Do not reference previous questions
                """
                        llm_csv = OllamaLLM(model="llama3", temperature=0)
                        agent = create_pandas_dataframe_agent(
                            llm_csv, df, verbose=True,
                            allow_dangerous_code=True,
                            handle_parsing_errors=True,
                            max_iterations=5,
                            max_execution_time=30
                        )
                        response = agent.run(enriched_prompt)

                else:
                    from langchain_experimental.agents import create_pandas_dataframe_agent

                    col_info = f"""
                Columns: {list(df.columns)}
                Dtypes:
                {df.dtypes.to_string()}
                Sample unique values per column:
                {df.apply(lambda c: c.unique()[:5] if c.dtype == 'object' else '').to_string()}
                """
                    enriched_prompt = f"""
                You are a data analyst. Answer ONLY the user's question using the dataframe.
                Do NOT answer anything else or make up context.

                {col_info}

                Question: {prompt}

                Rules:
                - Answer directly and concisely
                - Show the final value/result only
                - Do not reference previous questions
                """
                    llm_csv = OllamaLLM(model="llama3", temperature=0)
                    agent = create_pandas_dataframe_agent(
                        llm_csv, df, verbose=True,
                        allow_dangerous_code=True,
                        handle_parsing_errors=True,
                        max_iterations=5,
                        max_execution_time=30
                    )
                    response = agent.run(enriched_prompt)

                response_type = "text"

            except Exception as e:
                response = f"Could not process query: {str(e)}"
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