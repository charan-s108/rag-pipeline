# RAG Pipeline — v2.0

> A fully interactive demo that visualizes every stage of a Retrieval-Augmented Generation (RAG) pipeline — from document ingestion to grounded generation with citations.

[![React](https://img.shields.io/badge/React-18-61DAFB?style=for-the-badge&logo=react)](https://react.dev)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?style=for-the-badge&logo=fastapi)](https://fastapi.tiangolo.com)
[![Qdrant](https://img.shields.io/badge/Qdrant-Vector_DB-FF4136?style=for-the-badge)](https://qdrant.tech)
[![Gemini](https://img.shields.io/badge/Gemini-2.0_Flash-4285F4?style=for-the-badge&logo=google)](https://aistudio.google.com)
[![RAGAS](https://img.shields.io/badge/RAGAS-0.4.3-8B5CF6?style=for-the-badge)](https://docs.ragas.io)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

---

## What's new in v2.0

v1.0 was a fully client-side demo with fake embeddings and simulated retrieval.  
**v2.0 replaces every mock with a real backend, adds optional features, and integrates the official RAGAS evaluation framework:**

| Component | v1.0 (fake) | v2.0 (real) |
|---|---|---|
| Embeddings | `Math.random()` 384-dim | `gemini-embedding-001` 3072-dim |
| Vector store | JS array | Qdrant (Docker, HNSW) |
| Retrieval | Keyword scoring | Hybrid: vector + BM25 → RRF |
| Generation | Hardcoded template | `gemini-2.0-flash` with inline citations |
| File upload | Sample docs only | Real PDF / TXT / CSV upload |
| Query transform | — | HyDE (Hypothetical Document Embeddings) |
| Reranking | — | Vector score or LLM reranking |
| Evaluation | — | Official RAGAS framework (Answer Relevancy · Context Precision · Faithfulness) |
| Chunking | Fixed only | 5 strategies including Semantic (embedding-guided) |
| UI | Single view | Hero page + 7-stage interactive pipeline |

---

## Project Structure

```
rag-pipeline/
├── frontend/                        ← React 18 app (terminal-aesthetic UI)
│   ├── src/
│   │   ├── App.js                   ← 7-stage pipeline orchestrator
│   │   ├── components/
│   │   │   ├── HeroPage.js          ← Landing page (new in v2.0)
│   │   │   ├── PipelineConfig.js    ← Optional feature toggles (new in v2.0)
│   │   │   ├── PipelineSteps.js
│   │   │   ├── TerminalWindow.js
│   │   │   ├── LogLine.js
│   │   │   ├── ui.js
│   │   │   └── stages/
│   │   │       ├── IngestionStage.js
│   │   │       ├── ChunkingStage.js
│   │   │       ├── EmbeddingStage.js   ← Cosine similarity heatmap
│   │   │       ├── StoreStage.js
│   │   │       ├── RetrievalStage.js   ← HyDE panel, rerank badges
│   │   │       ├── GenerateStage.js    ← RAGAS panel, citation grounding
│   │   │       └── DashboardStage.js   ← Latency breakdown, PDF export
│   │   ├── utils/
│   │   │   ├── api.js               ← Fetch wrappers for all backend endpoints
│   │   │   └── helpers.js
│   │   ├── data/
│   │   │   └── sampleDocuments.js
│   │   └── styles/
│   │       ├── theme.js
│   │       └── global.css
│   └── package.json                 ← proxy → http://localhost:8000
│
├── backend/                         ← FastAPI (Python 3.12)
│   ├── main.py                      ← All /api/* endpoints
│   ├── pipeline/
│   │   ├── ingest.py                ← PDF (pymupdf4llm), TXT, CSV parsing
│   │   ├── chunk.py                 ← 5 strategies + quality scoring + semantic
│   │   ├── embed.py                 ← Gemini embedding (3072-dim)
│   │   ├── store.py                 ← Qdrant upsert / search / scroll
│   │   ├── retrieve.py              ← Vector + BM25 hybrid with RRF + dedup
│   │   ├── generate.py              ← Grounded generation with citations
│   │   ├── transform.py             ← HyDE query transformation (new in v2.0)
│   │   ├── rerank.py                ← Vector score + LLM reranking (new in v2.0)
│   │   └── evaluate.py              ← RAGAS evaluation framework (new in v2.0)
│   ├── tests/
│   │   ├── test_chunk.py
│   │   ├── test_chunk_v2.py         ← Semantic strategy + quality + recommend
│   │   ├── test_ingest.py
│   │   ├── test_retrieve.py
│   │   ├── test_generate_prompt.py
│   │   ├── test_transform.py        ← HyDE tests (new in v2.0)
│   │   ├── test_rerank.py           ← Rerank tests (new in v2.0)
│   │   └── test_evaluate.py         ← RAGAS tests (new in v2.0)
│   ├── docker-compose.yml           ← Qdrant vector database
│   ├── requirements.txt
│   └── .env.example
│
├── .gitignore
└── README.md
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| Frontend | React 18, inline CSS, JetBrains Mono |
| Backend | FastAPI, Uvicorn |
| PDF Parsing | pymupdf4llm |
| Embeddings | `gemini-embedding-001` (3072-dim) via google-genai |
| Vector Store | Qdrant (Docker), HNSW, cosine distance |
| Keyword Search | rank-bm25 (BM25Okapi) |
| Retrieval Fusion | Reciprocal Rank Fusion (RRF) |
| Generation | `gemini-2.0-flash` via google-genai |
| Evaluation | RAGAS 0.4.3 (Answer Relevancy · Context Precision · Faithfulness) |

---

## Pipeline Stages

| # | Stage | What happens |
|---|---|---|
| 01 | **Ingest** | Drag-and-drop PDF / TXT / CSV — parsed server-side with latency badge |
| 02 | **Chunk** | 5 strategies: Fixed, Recursive, Sentence, Structure-Aware, Semantic (embedding-guided) |
| 03 | **Embed** | `gemini-embedding-001` → 3072-dim vectors + cosine similarity heatmap |
| 04 | **Store** | Vectors upserted into Qdrant HNSW index |
| 05 | **Retrieve** | Hybrid dense + sparse + RRF · optional HyDE transform + dedup + reranking |
| 06 | **Generate** | `gemini-2.0-flash` with citations · optional SSE streaming · RAGAS evaluation |
| 07 | **Dashboard** | Live Qdrant metrics · latency breakdown per stage · PDF export |

---

## Optional Features (Pipeline Options)

All toggleable without restarting — configured via the ⚙ Pipeline Options panel:

| Feature | Stage | Cost |
|---|---|---|
| HyDE Query Transformation | Retrieval | 1 Gemini call |
| Chunk Deduplication | Retrieval | free |
| Vector Score Reranking | Retrieval | free |
| LLM Reranking | Retrieval | 1 Gemini call |
| SSE Streaming Generation | Generate | free |
| Chunk Quality Scores | Chunking | free |
| Semantic Chunking | Chunking | 1 Gemini batch call |
| RAGAS Evaluation | Generate | ~3 Gemini calls |

---

## Quick Start

### Prerequisites

- Docker
- Python 3.10+
- Node.js 18+
- Google Gemini API key → [aistudio.google.com](https://aistudio.google.com/app/apikey)

### 1. Start Qdrant

```bash
cd backend
docker compose up -d
```

### 2. Backend

```bash
cd backend
cp .env.example .env
# Set GEMINI_API_KEY in .env
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

### 3. Frontend

```bash
cd frontend
npm install
npm start
# → http://localhost:3000
```

### 4. Run Tests

```bash
cd backend
python -m pytest tests/ -v
# 99 tests, all passing
```

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Health check |
| `POST` | `/api/upload` | Upload PDF / TXT / CSV |
| `POST` | `/api/chunk` | Chunk document (5 strategies, optional quality scores) |
| `POST` | `/api/embed` | Embed chunks with Gemini |
| `POST` | `/api/store` | Store vectors in Qdrant |
| `POST` | `/api/retrieve` | Hybrid search (vector + BM25 + RRF) with optional dedup |
| `POST` | `/api/transform` | HyDE query transformation |
| `POST` | `/api/rerank` | Rerank retrieved chunks (vector score or LLM) |
| `POST` | `/api/generate` | Grounded generation with citations |
| `POST` | `/api/generate/stream` | SSE streaming generation |
| `POST` | `/api/evaluate` | RAGAS evaluation (Answer Relevancy · Context Precision · Faithfulness) |
| `POST` | `/api/recommend-strategy` | Auto-recommend chunking strategy for a document |
| `GET` | `/api/stats` | Live pipeline metrics from Qdrant |
| `POST` | `/api/reset` | Clear Qdrant collection and reset session |

Interactive docs: `http://localhost:8000/docs`

---

## Environment Variables

```bash
# backend/.env  (never committed — see .env.example)
GEMINI_API_KEY=your_key_here            # required

QDRANT_URL=http://localhost:6333        # optional

# Swap models without touching code
EMBEDDING_MODEL=gemini-embedding-001    # optional, default shown
GENERATION_MODEL=gemini-2.0-flash       # optional, default shown
```

---

## Supported File Types

| Format | Parser | Notes |
|---|---|---|
| `.pdf` | pymupdf4llm | Converted to Markdown |
| `.txt` | UTF-8 decode | Plain text |
| `.csv` | csv.reader | Rows joined as readable lines |

Max upload size: 10 MB.

---

## Roadmap

| Version | Feature |
|---|---|
| **v2.0** ✅ | Real backend, hybrid retrieval, RAGAS evaluation, HyDE, reranking, semantic chunking |
| **v3.0** 🔜 | Multiple LLM providers, Graph RAG, multi-document queries |

---

## Author

**Charan S**  
[GitHub](https://github.com/charan-s108) · [LinkedIn](https://linkedin.com/in/charan-s108) · [charansrinivas108@gmail.com](mailto:charansrinivas108@gmail.com)

⭐ If you find this helpful, consider giving it a star!
