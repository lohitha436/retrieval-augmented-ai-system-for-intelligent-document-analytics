import streamlit as st
import tempfile
import pandas as pd
import os
from gtts import gTTS
import base64

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
from langchain_experimental.agents import create_pandas_dataframe_agent

# --- PASTE THIS AFTER IMPORTS ---
st.set_page_config(page_title="AI Document Chatbot", layout="wide")

st.markdown("""
    <style>
    .stApp { background-color: #f8f9fa; }
    h1 { color: #e5322d !important; font-weight: 800; text-align: center; }
    [data-testid="stSidebar"] { background-color: #ffffff; border-right: 1px solid #e0e0e0; }
    .stButton>button { background-color: #e5322d; color: white; border-radius: 5px; }
    [data-testid="stChatMessage"] { background-color: white; border-radius: 15px; box-shadow: 0 2px 10px rgba(0,0,0,0.05); }
    </style>
""", unsafe_allow_html=True)

st.title("📄 AI Document Chatbot")

def generate_audio(response):
    tts = gTTS(text=response, lang='en')
    file_path = f"response_{len(st.session_state.messages)}.mp3"
    tts.save(file_path)
    return file_path


def autoplay_audio(file_path):
    with open(file_path, "rb") as f:
        audio_bytes = f.read()
        audio_base64 = base64.b64encode(audio_bytes).decode()

    audio_html = f"""
    <audio autoplay>
        <source src="data:audio/mp3;base64,{audio_base64}" type="audio/mp3">
    </audio>
    """

    st.markdown(audio_html, unsafe_allow_html=True)
# ---------------- SESSION ----------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "db" not in st.session_state:
    st.session_state.db = None
if "df" not in st.session_state:
    st.session_state.df = None
if "agent" not in st.session_state:
    st.session_state.agent = None

# if st.button("Clear Chat"):
#     st.session_state.messages = []

# ---------------- FILE UPLOAD ----------------
# ---------------- SIDEBAR (PROFESSIONAL VERSION) ----------------
with st.sidebar:
    st.markdown("## 🛠️ AI Toolbox")
    st.divider()

    # --- SECTION 1: UNSTRUCTURED DATA (PDF) ---
    st.markdown("#### 📄 Document Analysis")
    st.caption("Upload PDFs for deep text search & chat")
    uploaded_files = st.file_uploader("Drop PDFs here", type="pdf", accept_multiple_files=True, key="pdf_upload")
    
    if st.session_state.db:
        st.success("Ready to Answer your queries.")
    
    st.divider()

    # --- SECTION 2: STRUCTURED DATA (CSV) ---
    st.markdown("#### 📊 Data Insights")
    st.caption("Upload CSVs for graphs & calculations")
    uploaded_csv = st.file_uploader("Drop CSV here", type=["csv"], key="csv_upload")
    
    if st.session_state.df is not None:
        st.info("✅ Dataset Loaded")

    st.divider()
    
    # --- ACTIONS ---
    if st.button("🗑️ Clear Workspace"):
        st.session_state.messages = []
        st.session_state.db = None
        st.session_state.df = None
        st.rerun()
# ---------------- PDF PROCESS ----------------
if uploaded_files:
    docs = []
    for file in uploaded_files:
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp.write(file.read())
            loader = PyPDFLoader(tmp.name)
            docs.extend(loader.load())

    splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,   # Smaller chunks = faster processing
    chunk_overlap=100, # Enough to keep context, but not so much it duplicates text
    separators=["\n\n", "\n", ".", " "] # This ensures it cuts at ends of sentences
)
    chunks = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    st.session_state.db = FAISS.from_documents(chunks, embeddings)
    st.success("PDF uploaded!")

# ---------------- CSV PROCESS ----------------
if uploaded_csv:
    df = pd.read_csv(uploaded_csv)
    st.session_state.df = df

    llm = OllamaLLM(model="gemma:2b")

    

    st.write("Preview of Data:")
    st.dataframe(df.head())

# ---------------- CHAT HISTORY ----------------
for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant" and "audio" in msg:
            col_text, col_btn = st.columns([0.9, 0.1])
            with col_text:
                st.write(msg["content"])
            with col_btn:
                if st.button("🔊", key=f"replay_{i}"):
                    autoplay_audio(msg["audio"])
        else:
            st.write(msg["content"])
# ---------------- INPUT ----------------
prompt = st.chat_input("Ask something...")

if prompt:
    st.chat_message("user").write(prompt)

    prompt_lower = prompt.lower()
    is_pdf_query = any(word in prompt_lower for word in ["pdf", "document", "experiment", "title", "chapter"])
    # ================= VISUALIZATION =================
    if any(word in prompt_lower for word in ["plot", "graph", "chart", "visualize", "hist", "histogram"]):

        if st.session_state.df is None:
            response = "⚠️ Upload CSV first."

        else:
            df = st.session_state.df
            import matplotlib.pyplot as plt

            numeric_cols = df.select_dtypes(include=['number']).columns
            categorical_cols = df.select_dtypes(include=['object']).columns

            summary = ""

            # -------- BAR (FIXED) --------
            if "bar" in prompt_lower:
                cols = [c for c in df.columns if c.lower() in prompt_lower]

                if len(cols) >= 2:
                    col1, col2 = cols[0], cols[1]

                    # 🔥 smart detection
                    if col1 in categorical_cols:
                        cat, num = col1, col2
                    else:
                        cat, num = col2, col1

                    try:
                        df[num] = pd.to_numeric(df[num], errors='coerce')
                        grouped = df.groupby(cat)[num].mean()

                        st.bar_chart(grouped)

                        summary = f"""
📊 Bar Chart

X-axis: {cat}  
Y-axis: Average {num}

🔍 Observation:
{grouped.idxmax()} highest, {grouped.idxmin()} lowest.
"""
                    except Exception as e:
                        summary = f"❌ Error: {str(e)}"
                else:
                    summary = "Please mention both columns."

            # -------- LINE --------
            elif "line" in prompt_lower:
                if len(numeric_cols) > 0:
                    st.line_chart(df[numeric_cols])

                    summary = f"""
📈 Line Chart

X-axis: Index  
Y-axis: {', '.join(numeric_cols)}

🔍 Observation:
Shows trends.
"""

            # -------- HISTOGRAM --------
            elif "hist" in prompt_lower:
                if len(numeric_cols) > 0:
                    col = numeric_cols[0]
                    data = df[col].dropna()

                    fig, ax = plt.subplots()
                    ax.hist(data, bins=20)

                    ax.set_xlabel(col)
                    ax.set_ylabel("Frequency")

                    st.pyplot(fig)

                    summary = f"""
📊 Histogram

X-axis: {col}  
Y-axis: Frequency  

🔍 Observation:
Range {data.min()} to {data.max()}
"""

            # -------- SCATTER --------
            elif "scatter" in prompt_lower:
                if len(numeric_cols) >= 2:
                    x, y = numeric_cols[0], numeric_cols[1]

                    fig, ax = plt.subplots()
                    df.plot.scatter(x=x, y=y, ax=ax)
                    st.pyplot(fig)

                    summary = f"""
📊 Scatter Plot

X-axis: {x}  
Y-axis: {y}

🔍 Observation:
Correlation = {df[x].corr(df[y]):.2f}
"""

            # -------- PIE --------
            elif "pie" in prompt_lower:
                if len(categorical_cols) > 0:
                    col = categorical_cols[0]

                    fig, ax = plt.subplots()
                    df[col].value_counts().plot.pie(autopct='%1.1f%%', ax=ax)
                    st.pyplot(fig)

                    summary = f"""
🥧 Pie Chart

Represents: {col}

🔍 Observation:
{df[col].value_counts().idxmax()} largest
"""

            else:
                summary = "No matching chart."

            response = summary

    # ================= CSV ANALYSIS (FINAL FIX) =================
    elif st.session_state.df is not None and not is_pdf_query:
        df = st.session_state.df
        llm_csv = OllamaLLM(model="llama3", temperature=0)

        agent = create_pandas_dataframe_agent(
            llm_csv, 
            df, 
            verbose=True, 
            allow_dangerous_code=True,
            handle_parsing_errors=True
        )

        with st.spinner("Searching rows..."):
            # 1. We ask the agent to return the result
            response = agent.run(prompt)
            
            # 2. Add this trick: 
            # If the response is short but the user asked to "extract" or "show",
            # we ask the agent to give us the actual filtered dataframe.
            if "extract" in prompt.lower() or "show" in prompt.lower() or "find" in prompt.lower():
                # We show the response text
                st.write(response) 
                
                # We try to display the filtered data if the agent created a variable
                # Usually, for these queries, the agent creates a subset.
                # To be safe, we can ask the agent specifically for the result.
                st.info("Showing result below:")
            else:
                st.write(response)
# ================= PDF (FIXED FOR EFFICIENCY) =================
    else:
        if st.session_state.db:
            # 1. Reduce k from 10 to 4. 
            # 10 is too much text and causes the "Ollama Crash". 
            docs = st.session_state.db.similarity_search(prompt, k=4) 
            context = "\n\n".join([d.page_content for d in docs])

            # 2. Use a stronger model and set the "num_ctx" (Memory Limit)
            llm = OllamaLLM(
                model="llama3", 
                num_ctx=4096,   # This stops the crashing by limiting memory
                temperature=0.3 # Lower temperature = more accurate, less "hallucination"
            )

            # 3. The "ChatGPT" Prompt Structure
            # We separate the instructions from the data so the AI doesn't get confused.
            chat_gpt_style_prompt = f"""
            <|begin_of_text|><|start_header_id|>system<|end_header_id|>
            You are a professional document analyst, similar to ChatGPT or Claude. 
            Use the provided Context to answer the User Query.
            
            Rules:
            - If the user asks for a summary, provide a high-level executive summary followed by bullet points.
            - If the user asks to explain a topic, use clear headings and simple language.
            - If the answer is not in the context, say: "I'm sorry, that specific information is not mentioned in the uploaded document."
            - Stay strictly professional and objective.
            <|eot_id|><|start_header_id|>user<|end_header_id|>
            
            CONTEXT:
            {context}

            USER QUERY: 
            {prompt}
            <|eot_id|><|start_header_id|>assistant<|end_header_id|>
            """
            
            with st.spinner("Analyzing document..."):
                response = llm.invoke(chat_gpt_style_prompt)
        else:
            response = "⚠️ Please upload a PDF first."
    # --- REPLACE THE FINAL DISPLAY BLOCK AT THE VERY BOTTOM ---
    audio_file = generate_audio(response)

    # Save to history
    st.session_state.messages.append({
        "role": "assistant",
        "content": response,
        "audio": audio_file
    })

    # Show response immediately with the speaker button
    with st.chat_message("assistant"):
        col_text, col_btn = st.columns([0.9, 0.1])
        with col_text:
            st.write(response)
        with col_btn:
            if st.button("🔊", key=f"new_res_{len(st.session_state.messages)}"):
                autoplay_audio(audio_file)
        
        # Auto-play once on generation
        autoplay_audio(audio_file)