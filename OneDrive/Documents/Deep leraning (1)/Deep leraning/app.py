# ==========================================================
# SAFETY FIX (avoid transformers ↔ keras crash)
# ==========================================================
import os
os.environ["TF_KERAS"] = "1"

# ==========================================================
# IMPORTS
# ==========================================================
import streamlit as st
import tempfile
from pypdf import PdfReader

import google.generativeai as genai

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# ==========================================================
# GEMINI CONFIG
# ==========================================================
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

# ==========================================================
# STREAMLIT CONFIG
# ==========================================================
st.set_page_config(
    page_title="RAG PDF Assistant",
    page_icon="📄",
    layout="wide"
)

st.title("📚 RAG PDF Assistant")

# ==========================================================
# PDF TEXT EXTRACTION (NO OCR – EXACT METHOD YOU PROVIDED)
# ==========================================================
def extract_text_from_pdf(uploaded_file):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.read())
        pdf_path = tmp.name

    reader = PdfReader(pdf_path)

    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""

    print("Extracted Characters (PyPDF):", len(text))
    return text.strip()

# ==========================================================
# TEXT SPLITTING (EXACT METHOD YOU REQUIRED)
# ==========================================================
def split_text(final_text):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = text_splitter.split_text(final_text)
    print("Chunks Count:", len(chunks))
    return chunks

# ==========================================================
# VECTOR STORE
# ==========================================================
def create_vectorstore(chunks):
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    return Chroma.from_texts(
        texts=chunks,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )

# ==========================================================
# GEMINI LLM (FIXED — NO TUPLES, NO CRASH)
# ==========================================================
class GeminiLLM:
    def __init__(self):
        self.model = genai.GenerativeModel("gemini-2.5-flash")

    def invoke(self, prompt: str):
        response = self.model.generate_content(
            str(prompt),
            generation_config={
                "temperature": 0.1,
                "max_output_tokens": 300
            }
        )
        return response.text.strip()

# ==========================================================
# FORMAT DOCUMENTS
# ==========================================================
def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)

# ==========================================================
# RAG CHAIN (STRICT, ACCURATE, NON-HALLUCINATING)
# ==========================================================
def build_rag_chain(vectordb):
    retriever = vectordb.as_retriever(search_kwargs={"k": 4})
    llm = GeminiLLM()

    prompt = PromptTemplate(
        template="""
Answer the question using ONLY the information in the context.
Do not repeat the context or the instructions.
Summarize in your own words.
If the answer is not explicitly present, say:
"The document does not provide this information."

Context:
{context}

Question:
{question}

Answer in 3 to 5 concise bullet points.
""",
        input_variables=["context", "question"]
    )

    return (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt
        | (lambda x: x.to_string())  # 🔥 CRITICAL FIX
        | llm.invoke
        | StrOutputParser()
    )

# ==========================================================
# SESSION STATE
# ==========================================================
if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None

# ==========================================================
# SIDEBAR
# ==========================================================
with st.sidebar:
    st.header("📄 Upload PDF")

    uploaded_file = st.file_uploader(
        "Upload a PDF document",
        type=["pdf"]
    )

    if uploaded_file and st.button("Process Document"):
        with st.spinner("Processing document..."):
            text = extract_text_from_pdf(uploaded_file)

            if len(text) < 200:
                st.error("No readable text found in this PDF.")
                st.stop()

            chunks = split_text(text)
            vectordb = create_vectorstore(chunks)
            st.session_state.rag_chain = build_rag_chain(vectordb)

            st.success("Document processed successfully.")

# ==========================================================
# CHAT UI
# ==========================================================
if st.session_state.rag_chain is None:
    st.info("Upload and process a PDF to start asking questions.")
else:
    question = st.chat_input("Ask a question about the document")

    if question:
        with st.spinner("Thinking..."):
            answer = st.session_state.rag_chain.invoke(question)

        st.markdown("### 🤖 Answer")
        st.write(answer)
