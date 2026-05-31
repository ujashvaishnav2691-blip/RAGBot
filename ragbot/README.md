# RAGBot 🤖

**Upload any PDF. Ask anything. Get cited answers.**

A production-ready Retrieval-Augmented Generation (RAG) system built with LangChain, FAISS, and OpenAI. Features a clean web UI and a full REST API.

[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://python.org)
[![LangChain](https://img.shields.io/badge/LangChain-0.2-green)](https://langchain.com)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green)](https://fastapi.tiangolo.com)
[![OpenAI](https://img.shields.io/badge/OpenAI-GPT3.5-orange)](https://openai.com)

---

## How It Works

```
PDF Upload → Text Extraction → Chunking → Embedding (OpenAI)
    → FAISS Vector Index → MMR Retrieval → GPT-3.5 Generation → Cited Answer
```

1. **Ingest** — PDF is loaded, split into 800-token chunks with 100-token overlap
2. **Embed** — Each chunk is embedded via OpenAI's `text-embedding-ada-002`
3. **Index** — Embeddings stored in FAISS for fast cosine similarity search
4. **Retrieve** — Top 4 most relevant chunks retrieved using Maximal Marginal Relevance (MMR)
5. **Generate** — GPT-3.5-turbo generates a grounded answer from retrieved context

---

## Quick Start

### 1. Set your OpenAI API key

```bash
export OPENAI_API_KEY="sk-..."
```

### 2. Install & run

```bash
pip install -r requirements.txt
uvicorn app:app --reload --port 8000
```

### 3. Open the UI

Navigate to http://localhost:8000 — upload a PDF and start asking questions.

---

## API

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Web UI |
| GET | `/health` | Status + loaded docs |
| POST | `/upload` | Upload & index a PDF |
| POST | `/ask` | Ask a question |
| GET | `/docs-list` | List indexed documents |
| DELETE | `/docs/{doc_id}` | Remove a document |

### Upload

```bash
curl -X POST http://localhost:8000/upload -F "file=@paper.pdf"
```

### Ask

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the main conclusions?", "doc_id": "paper"}'
```

### Response

```json
{
  "question": "What are the main conclusions?",
  "answer": "The study concludes that transformer-based models outperform RNNs on NLP benchmarks by 15% on average, particularly for long-range dependencies.",
  "sources": [
    "[Page 8] The experimental results demonstrate that attention mechanisms capture dependencies...",
    "[Page 9] Table 3 shows F1 scores across five benchmark datasets..."
  ],
  "doc_id": "paper",
  "processing_time_ms": 1243.5
}
```

---

## Project Structure

```
ragbot/
├── app.py              # FastAPI routes
├── rag_engine.py       # Core RAG logic (ingest, query, manage indices)
├── static/
│   └── index.html      # Web UI
├── uploads/            # Uploaded PDFs (auto-created)
├── indices/            # FAISS indices (auto-created, persisted)
├── requirements.txt
└── README.md
```

---

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | required | Your OpenAI API key |
| `chunk_size` | 800 | Token size per chunk (in `rag_engine.py`) |
| `chunk_overlap` | 100 | Overlap between chunks |
| `k` | 4 | Number of chunks to retrieve per query |
| `model_name` | `gpt-3.5-turbo` | LLM used for generation |

---

## Author

**Ujash Vaishnav** — AI & ML Engineer, London UK  
🔗 [LinkedIn](https://linkedin.com/in/ujash-vaishnav0311) | 💻 [Portfolio](https://ujashvaishnav2691-blip.github.io/Uv0311/)
