"""
RAG Assistant — Chat with PDF + URL
=====================================
LangChain + Groq (Llama 3.3 70B) + FAISS + HuggingFace Embeddings (free)

Run: streamlit run app.py
"""

import os
import re
import requests
import tempfile
import streamlit as st
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceInferenceAPIEmbeddings
from langchain_classic.chains import ConversationalRetrievalChain
from langchain_classic.memory import ConversationBufferMemory
from langchain_classic.prompts import PromptTemplate

load_dotenv()

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Assistant",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 RAG Assistant")
st.caption("LangChain · Groq (Llama 3.3 70B) · FAISS · Chat with PDF + URL")

# ── Session state ─────────────────────────────────────────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "chain" not in st.session_state:
    st.session_state.chain = None
if "sources_loaded" not in st.session_state:
    st.session_state.sources_loaded = []

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuration")

    groq_key = st.text_input(
        "Groq API Key (free)",
        type="password",
        help="console.groq.com — no card needed"
    )
    hf_key = st.text_input(
        "HuggingFace API Key (free)",
        type="password",
        help="huggingface.co/settings/tokens — free account, read token"
    )

    st.markdown("---")
    st.markdown("**Get free keys:**")
    st.markdown("🔑 [console.groq.com](https://console.groq.com)")
    st.markdown("🤗 [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)")
    st.markdown("---")

    st.subheader("📄 Add Sources")

    # PDF upload
    uploaded_files = st.file_uploader(
        "Upload PDF(s)",
        type=["pdf"],
        accept_multiple_files=True
    )

    # URL input
    url_input = st.text_area(
        "Enter URL(s) — one per line",
        placeholder="https://en.wikipedia.org/wiki/Artificial_intelligence\nhttps://example.com/report",
        height=100
    )

    build_btn = st.button("🔨 Build Knowledge Base", use_container_width=True, type="primary")

    st.markdown("---")
    st.markdown("**How it works:**")
    st.markdown("1. 📥 Load PDF + URL content")
    st.markdown("2. ✂️ Chunk into passages")
    st.markdown("3. 🔢 Embed with HuggingFace")
    st.markdown("4. 🗄️ Store in FAISS vector DB")
    st.markdown("5. 💬 Chat with Groq LLM + retrieval")
    st.markdown("---")
    st.caption("Built by Neha Chinnam | SRM University AP")

# ── Build Knowledge Base ──────────────────────────────────────────────────────
def build_knowledge_base(pdfs, urls, groq_api_key, hf_api_key):
    documents = []
    loaded_sources = []

    # Load PDFs
    for pdf in pdfs:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(pdf.read())
            tmp_path = tmp.name
        loader = PyPDFLoader(tmp_path)
        docs = loader.load()
        documents.extend(docs)
        loaded_sources.append(f"📄 {pdf.name} ({len(docs)} pages)")

    # Load URLs
    for url in urls:
        url = url.strip()
        if not url:
            continue
        try:
            loader = WebBaseLoader(url)
            docs = loader.load()
            documents.extend(docs)
            loaded_sources.append(f"🌐 {url} ({len(docs)} chunks)")
        except Exception as e:
            st.warning(f"Could not load {url}: {e}")

    if not documents:
        return None, []

    # Chunk
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=["\n\n", "\n", ".", " "]
    )
    chunks = splitter.split_documents(documents)

    # Embed with HuggingFace Inference API (free, no local model)
    from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
    embeddings = FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")

    # FAISS vector store
    vectorstore = FAISS.from_documents(chunks, embeddings)

    # LLM
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0.2,
        api_key=groq_api_key,
    )

    # Memory
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer"
    )

    # Custom prompt
    prompt_template = """You are a helpful AI assistant answering questions based on the provided documents.
Use the context below to answer the question accurately and concisely.
If the answer is not in the context, say "I couldn't find this in the provided documents."
Always cite which document or source your answer comes from when possible.

Context:
{context}

Chat History:
{chat_history}

Question: {question}

Answer:"""

    prompt = PromptTemplate(
        input_variables=["context", "chat_history", "question"],
        template=prompt_template
    )

    # RAG chain
    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vectorstore.as_retriever(search_kwargs={"k": 4}),
        memory=memory,
        return_source_documents=True,
        combine_docs_chain_kwargs={"prompt": prompt},
        output_key="answer",
    )

    return chain, loaded_sources, len(chunks)


# ── Build button logic ────────────────────────────────────────────────────────
if build_btn:
    if not groq_key or not hf_key:
        st.error("Please enter both API keys in the sidebar.")
    elif not uploaded_files and not url_input.strip():
        st.error("Please upload at least one PDF or enter a URL.")
    else:
        urls = [u.strip() for u in url_input.strip().split("\n") if u.strip()]
        with st.spinner("Building knowledge base... this takes ~30 seconds"):
            try:
                result = build_knowledge_base(uploaded_files, urls, groq_key, hf_key)
                chain, sources, chunk_count = result
                if chain:
                    st.session_state.chain = chain
                    st.session_state.sources_loaded = sources
                    st.session_state.chat_history = []
                    st.success(f"✅ Knowledge base ready! {chunk_count} chunks indexed.")
                    for s in sources:
                        st.markdown(f"- {s}")
                else:
                    st.error("No documents loaded. Check your files/URLs.")
            except Exception as e:
                st.error(f"Error building knowledge base: {e}")

# ── Chat Interface ────────────────────────────────────────────────────────────
st.markdown("---")

if st.session_state.chain is None:
    st.info("👈 Add your API keys, upload a PDF or enter a URL, then click **Build Knowledge Base** to start chatting.")
else:
    # Show loaded sources
    with st.expander(f"📚 Knowledge base: {len(st.session_state.sources_loaded)} source(s) loaded"):
        for s in st.session_state.sources_loaded:
            st.markdown(f"- {s}")

    # Display chat history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and "sources" in msg:
                with st.expander("📎 Sources used"):
                    for src in msg["sources"]:
                        st.caption(f"• {src}")

    # Chat input
    user_input = st.chat_input("Ask anything about your documents...")

    if user_input:
        # Show user message
        with st.chat_message("user"):
            st.markdown(user_input)
        st.session_state.chat_history.append({"role": "user", "content": user_input})

        # Get answer
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    response = st.session_state.chain.invoke({"question": user_input})
                    answer = response["answer"]
                    source_docs = response.get("source_documents", [])

                    st.markdown(answer)

                    # Show sources
                    source_labels = []
                    if source_docs:
                        with st.expander("📎 Sources used"):
                            seen = set()
                            for doc in source_docs:
                                src = doc.metadata.get("source", "Unknown")
                                page = doc.metadata.get("page", "")
                                label = f"{src}" + (f" (page {int(page)+1})" if page != "" else "")
                                if label not in seen:
                                    st.caption(f"• {label}")
                                    source_labels.append(label)
                                    seen.add(label)

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": source_labels
                    })

                except Exception as e:
                    st.error(f"Error: {e}")

    # Clear chat button
    if st.session_state.chat_history:
        if st.button("🗑️ Clear chat history"):
            st.session_state.chat_history = []
            st.rerun()
