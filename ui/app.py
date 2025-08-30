import os
import shutil
from dotenv import load_dotenv
import streamlit as st

# ------------------ Env / Secrets (safe locally + cloud) ------------------
load_dotenv()
HF_TOKEN = None
try:
    # Only present if you add a secret in Streamlit Cloud / HF Spaces
    HF_TOKEN = st.secrets["HUGGINGFACEHUB_API_TOKEN"]
except Exception:
    HF_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN")

if HF_TOKEN:
    # used only by the hosted-embeddings fallback
    os.environ["HUGGINGFACEHUB_API_TOKEN"] = HF_TOKEN

# ------------------ LangChain imports ------------------
from langchain_community.vectorstores import FAISS

# local helper (works whether you run from repo root or /ui)
try:
    from ui.create_index import load_file_and_split
except ImportError:
    from create_index import load_file_and_split

# ------------------ Streamlit setup ------------------
st.set_page_config(page_title="SmartRAG", layout="centered")
st.title("📄 SmartRAG — Upload → Index → Ask")
st.caption("PDF / CSV / TXT → FAISS + MiniLM → Ask with FLAN-T5 (local Transformers)")

DATA_DIR = "data"
INDEX_DIR = "faiss_index"
os.makedirs(DATA_DIR, exist_ok=True)

# ------------------ Embeddings (CPU + hosted fallback) ------------------
@st.cache_resource
def get_embeddings():
    """
    1) Try local CPU embeddings (sentence-transformers) to avoid Torch meta-tensor issue on Windows.
    2) If that fails, fall back to hosted Hugging Face embeddings (uses your HF token).
    """
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"}  # force CPU
        )
    except Exception as e:
        st.warning(f"Local embeddings failed ({e}). Falling back to Hugging Face Inference API.")
        from langchain_community.embeddings import HuggingFaceHubEmbeddings
        return HuggingFaceHubEmbeddings(
            repo_id="sentence-transformers/all-MiniLM-L6-v2",
            task="feature-extraction"
        )

# ------------------ LLM (local Transformers pipeline) ------------------
@st.cache_resource
def get_llm():
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
    from langchain_huggingface import HuggingFacePipeline

    model_id = "google/flan-t5-base"
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_id,
        low_cpu_mem_usage=True,  # smoother load on CPU
    )
    gen = pipeline(
        "text2text-generation",
        model=model,
        tokenizer=tok,
        device_map="cpu",       # keep on CPU (Windows-friendly)
        max_new_tokens=256,     # length of the generated answer
        # do_sample=False   # greedy (default) -> stable answers, no 'temperature' warning
    )
    return HuggingFacePipeline(pipeline=gen)

embeddings = get_embeddings()
llm = get_llm()

# ---------------- Small helpers to keep inputs <512 tokens ----------------
MAX_CONTEXT_CHARS = 1800   # ~450 tokens; safe for FLAN-T5 base with prompt overhead
MAX_DOCS = 2               # use top-2 chunks to stay short

def build_context(docs):
    """Join top docs and hard-truncate to a safe size."""
    joined = "\n\n".join(d.page_content[:900] for d in docs[:MAX_DOCS])
    return joined[:MAX_CONTEXT_CHARS]

def make_prompt(context, question):
    # Short, T5-friendly prompt
    return (
        "Answer the question using only the context. Be concise.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )

# ---------------- File upload & indexing ----------------
st.subheader("1) Upload & Build Index")
uploaded_file = st.file_uploader(
    "Drag & drop a file (≤200MB)",
    type=["pdf", "csv", "txt"],
    help="Supported: PDF, CSV, TXT"
)

if uploaded_file is not None:
    file_path = os.path.join(DATA_DIR, uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    st.success(f"✅ Saved: {uploaded_file.name}")

    with st.spinner("🔄 Building FAISS index..."):
        try:
            docs = load_file_and_split(file_path)
            # Replace previous index to keep a single active index
            if os.path.exists(INDEX_DIR):
                shutil.rmtree(INDEX_DIR)
            db = FAISS.from_documents(docs, embeddings)
            db.save_local(INDEX_DIR)
            st.success("✅ Index created successfully.")
        except Exception as e:
            st.error(f"Indexing failed: {e}")

st.markdown("---")

# ----------------------- QA -----------------------
st.subheader("2) Ask a Question")
question = st.text_input("Type your question about the uploaded file")
go = st.button("Get Answer")

if go:
    if not os.path.exists(INDEX_DIR):
        st.warning("No index found. Please upload a file first.")
    elif not question:
        st.info("Enter a question to proceed.")
    else:
        try:
            db = FAISS.load_local(INDEX_DIR, embeddings, allow_dangerous_deserialization=True)
            retriever = db.as_retriever(search_kwargs={"k": MAX_DOCS})

            # Manual RAG to control input size for T5
            docs = retriever.get_relevant_documents(question)
            context = build_context(docs)
            prompt = make_prompt(context, question)

            answer = llm.invoke(prompt)

            st.subheader("📘 Answer")
            st.write(answer)

            with st.expander("Sources"):
                for i, d in enumerate(docs[:MAX_DOCS], 1):
                    st.markdown(f"**{i}.** {getattr(d, 'metadata', {})}")
                    st.code(getattr(d, 'page_content', "")[:800])

        except Exception as e:
            st.error(f"Error during QA: {e}")
