# 🧠 RAG Assistant — Chat with PDF + URL

A production-grade Retrieval-Augmented Generation (RAG) system built with **LangChain**, **Groq (GPT-OSS 120B)**, and **FAISS** that lets you chat with any PDF document or website URL.

---

## Architecture

```
PDF / URL Input
      │
      ▼
┌─────────────────────────┐
│  Document Loader        │  ← PyPDFLoader + WebBaseLoader (LangChain)
└─────────┬───────────────┘
          │ raw text
          ▼
┌─────────────────────────┐
│  Text Chunker           │  ← RecursiveCharacterTextSplitter (1000 chars, 150 overlap)
└─────────┬───────────────┘
          │ chunks
          ▼
┌─────────────────────────┐
│  Embeddings              │  ← FastEmbed BAAI/bge-small-en-v1.5 (free, local)
└─────────┬───────────────┘
          │ vectors
          ▼
┌─────────────────────────┐
│  FAISS Vector Store     │  ← Top-4 chunk retrieval per query
└─────────┬───────────────┘
          │ relevant chunks
          ▼
┌─────────────────────────┐
│  Groq LLM (GPT-OSS 120B)│  ← ConversationalRetrievalChain with memory
└─────────┬───────────────┘
          │
          ▼
   Answer + Source Citations
```

**Key RAG design patterns used:**

- `RecursiveCharacterTextSplitter` with overlap to preserve context across chunks
- `FAISS` for fast similarity search (top-k retrieval)
- `ConversationBufferMemory` for multi-turn chat with history
- Custom `PromptTemplate` that enforces source citation
- `ConversationalRetrievalChain` — combines retrieval + generation in one pipeline

---

## Setup

```
git clone https://github.com/nehachinnam956/rag-assistant
cd rag-assistant
pip install -r requirements.txt
cp .env.example .env
# Add your keys to .env
streamlit run app.py
```

### Free API Keys needed:

| Key               | Where                                                                    | Cost |
| ----------------- | ------------------------------------------------------------------------ | ---- |
| Groq API Key      | [console.groq.com](https://console.groq.com)                             | Free |
| HuggingFace Token | [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) | Free |

---

## Features

- Upload multiple PDFs simultaneously
- Load multiple URLs simultaneously
- Mix PDFs + URLs in the same knowledge base
- Multi-turn conversation with memory
- Source citations shown for every answer
- Clear chat history button

---

## Tech Stack

- **LangChain** — document loading, chunking, chain orchestration
- **FAISS** — vector similarity search
- **FastEmbed** — free local sentence embeddings (BAAI/bge-small-en-v1.5)
- **Groq / GPT-OSS 120B** — free LLM for generation
- **Streamlit** — interactive UI

---

*Built by Bhagavathi Neha Chinnam | SRM University AP | github.com/nehachinnam956*
