# 🔗 **RAG Pipeline v2.0** — Build, Inspect and Evaluate Production RAG Systems

> ***Every RAG system fails in ways that are invisible until you look inside. This tool gives you full visibility into every stage — from document ingestion to grounded generation — so you can understand what your retrieval is actually doing, why your answers are right or wrong, and how to improve them.***

[![React](https://img.shields.io/badge/React-18-61DAFB?style=for-the-badge&logo=react)](https://react.dev)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?style=for-the-badge&logo=fastapi)](https://fastapi.tiangolo.com)
[![LangChain](https://img.shields.io/badge/LangChain-1.2-1C3C3C?style=for-the-badge&logo=langchain)](https://python.langchain.com)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.1-1C3C3C?style=for-the-badge)](https://langchain-ai.github.io/langgraph)
[![Qdrant](https://img.shields.io/badge/Qdrant-Vector_DB-FF4136?style=for-the-badge)](https://qdrant.tech)
[![Gemini](https://img.shields.io/badge/Gemini-2.5_Flash-4285F4?style=for-the-badge&logo=google)](https://aistudio.google.com)
[![RAGAS](https://img.shields.io/badge/RAGAS-0.4.3-8B5CF6?style=for-the-badge)](https://docs.ragas.io)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Active-brightgreen?style=for-the-badge)](https://github.com/charan-s108/rag-pipeline)

---

## 🎯 What problem does this solve?

Building a RAG system is straightforward. Building one that actually works well is not.

Most RAG failures come down to decisions made early in the pipeline — the wrong chunking strategy, embeddings that don't capture semantic meaning, a retrieval step that returns plausible-looking but irrelevant chunks, or a response that sounds confident but isn't grounded in the source. These failures are hard to diagnose because every stage is a black box.

**RAG Pipeline v2.0 opens that black box.** It runs a fully real pipeline — real embeddings, real vector search, real generation — and gives you complete visibility at every stage so you can:

- **Choose the right chunking strategy** for your document type and see quality scores for each chunk
- **Inspect embedding geometry** with a cosine similarity heatmap to understand how semantically related your chunks are
- **Compare retrieval approaches** — pure vector, BM25, hybrid RRF — and see exactly which chunks were retrieved, their scores, and why
- **Experiment with retrieval enhancements** — HyDE query transformation, LLM reranking, deduplication — and measure their impact
- **Evaluate generation quality** with the official RAGAS framework (Answer Relevancy · Context Precision · Faithfulness) on every response
- **Trace citations** back to source chunks with keyword overlap verification
- **Export results** as a PDF report for sharing or documentation

Whether you are building your first RAG system or debugging a production one, this pipeline gives you the instrumentation to understand what is happening and why.

---

## 🎥 **Demo**

![RAG Pipeline Demo](frontend/public/rag-pipeline-demo.gif)

---

## ⚡ Tech Stack

| Component | Tool | Purpose |
| --- | --- | --- |
| Frontend | React 18 | Interactive pipeline UI |
| Styling | Inline CSS + CSS Variables | Dark terminal aesthetic |
| Typography | JetBrains Mono | Monospace terminal font |
| State Management | React Hooks | Per-stage pipeline state |
| Backend | FastAPI + Uvicorn | REST API for all pipeline stages |
| Orchestration | LangGraph 1.1 | Typed StateGraph — query pipeline graph |
| LLM Interface | LangChain 1.2 | Standard components across all LLM calls |
| PDF Parsing | pymupdf4llm → PyMuPDF → pytesseract | 3-strategy fallback chain |
| Embeddings | `GoogleGenerativeAIEmbeddings` via `gemini-embedding-001` (3072-dim) | Real semantic vectors |
| Vector Store | `langchain-qdrant` + Qdrant (Docker, HNSW) | Approximate nearest neighbor search |
| Keyword Search | `BM25Retriever` (langchain-community) | Sparse lexical retrieval |
| Retrieval Fusion | Reciprocal Rank Fusion (RRF) | Combines dense + sparse results |
| Generation | `ChatGoogleGenerativeAI` via `gemini-2.5-flash` | Grounded answers with inline citations |
| Tracing | LangSmith (opt-in) | Full pipeline trace visibility |
| Evaluation | RAGAS 0.4.3 | Answer Relevancy · Context Precision · Faithfulness |

---

## 🔗 Pipeline Stages

```
1️⃣  INGEST
    └─ Upload PDF, TXT or CSV — parsed server-side
    └─ PDF uses a 3-strategy fallback chain:
         pymupdf4llm (structured PDFs → Markdown)
         → PyMuPDF plain text (text-layer PDFs)
         → pytesseract OCR (scanned / image-only PDFs)
    └─ Terminal shows real-time processing logs + latency badge

2️⃣  CHUNK
    └─ 5 strategies to match your document type:
         Fixed Boundary  — consistent size, word-boundary snapping
         Recursive       — splits on paragraphs then sentences
         Sentence-Level  — preserves sentence integrity
         Structure-Aware — respects headers, sections, lists
         Semantic        — embedding-guided boundary detection (finds natural topic shifts)
    └─ Auto-recommends the best strategy for your document
    └─ Optional chunk quality scores (coherence, density, boundary cleanness)
    └─ Chunk overlap visualization between consecutive chunks

3️⃣  EMBED
    └─ Embeds all chunks via gemini-embedding-001 → 3072-dim vectors
    └─ Terminal logs each embedding with vector preview
    └─ Cosine similarity heatmap reveals semantic relationships between chunks
         — high similarity clusters may indicate redundancy
         — low similarity across all chunks may indicate poor chunking

4️⃣  STORE
    └─ Vectors upserted into a Qdrant HNSW collection
    └─ Shows document count, chunk count, vector count + latency badge
    └─ HNSW index config visible (algorithm, metric, efConstruction)
    └─ Full indexed vectors table

5️⃣  RETRIEVE
    └─ Runs hybrid search: dense vector (Qdrant) + sparse BM25 → fused with RRF
    └─ Per-chunk badges: retrieval method · RRF score · cosine similarity
    └─ Optional HyDE: generates a hypothetical answer and embeds it instead of the raw query
         — improves recall for questions phrased differently from the source text
    └─ Optional deduplication: removes near-identical chunks before ranking
    └─ Optional reranking: re-sort by raw vector score or ask Gemini to judge relevance order

6️⃣  GENERATE
    └─ gemini-2.5-flash generates a grounded response with inline [1] [2] [3] citations
    └─ Optional SSE streaming — tokens arrive in real time
    └─ Citation grounding panel: traces each cited sentence back to its source chunk
         with keyword overlap scoring to verify the claim is actually in the context
    └─ Optional RAGAS evaluation:
         Answer Relevancy   — does the response address the question?
         Context Precision  — how much of the retrieved context was actually useful?
         Faithfulness       — are the response claims supported by the retrieved context?
    └─ Per-chunk context relevance breakdown

7️⃣  DASHBOARD
    └─ Live Qdrant metrics (vectors, documents, index algorithm)
    └─ Per-stage latency breakdown with visual bars and total pipeline time
    └─ Active optional features summary with stage tags and cost badges
    └─ Export full pipeline report as PDF
```

---

## ⚙️ Optional Features

All toggleable without restarting — configured via the **⚙ Pipeline Options** panel:

| Feature | Stage | Cost |
| --- | --- | --- |
| HyDE Query Transformation | Retrieval | 1 Gemini call |
| Chunk Deduplication | Retrieval | free |
| Vector Score Reranking | Retrieval | free |
| LLM Reranking | Retrieval | 1 Gemini call |
| SSE Streaming Generation | Generate | free |
| Chunk Quality Scores | Chunking | free |
| Semantic Chunking | Chunking | 1 Gemini batch call |
| RAGAS Evaluation | Generate | ~3 Gemini calls |

---

## 🚀 Quick Start

### Prerequisites

- Docker
- Python 3.10+
- Node.js 18+
- Google Gemini API key → [aistudio.google.com](https://aistudio.google.com/app/apikey)

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/charan-s108/rag-pipeline.git
cd rag-pipeline

# 2. Start Qdrant
cd backend
docker compose up -d

# 3. Set up backend
cp .env.example .env
# Add your GEMINI_API_KEY to .env
pip install -r requirements.txt
uvicorn main:app --reload --port 8000

# 4. Start frontend (new terminal)
cd frontend
npm install
npm start

# 5. Open browser
open http://localhost:3000
```

### Run Tests

```bash
cd backend
python -m pytest tests/ -v
# 113 tests · all passing · no API calls required
```

---

## 📦 Dependencies

**Backend**
```
fastapi · uvicorn · google-genai
langchain · langchain-core · langchain-community · langchain-google-genai
langchain-qdrant · langchain-text-splitters · langgraph
qdrant-client · rank-bm25 · pymupdf4llm · PyMuPDF · ragas
```

**Frontend**
```json
{
  "react": "^18.2.0",
  "react-dom": "^18.2.0",
  "react-scripts": "5.0.1"
}
```

Zero external UI libraries. No Tailwind, no component kits, no state management libraries.

---

## 🗺️ Roadmap

| Version | Status | Highlights |
| --- | --- | --- |
| v1.0 | ✅ shipped | Client-side only, simulated embeddings and retrieval |
| v2.0 | ✅ shipped | Real backend, Gemini, Qdrant, RAGAS, HyDE, reranking, semantic chunking |
| v2.1 | ✅ shipped | LangChain components throughout, LangGraph orchestration, LangSmith tracing |
| v3.0 | 🔜 planned | Multiple LLM providers, Graph RAG, multi-document queries |

---

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📝 License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) file for details.

---

## 👨‍💻 Author

**Charan S**  
🔗 [GitHub](https://github.com/charan-s108) | 💼 [LinkedIn](https://linkedin.com/in/charan-s108) | 📧 [charansrinivas108@gmail.com](mailto:charansrinivas108@gmail.com)

---

### 🎉 Built with ❤️ for the AI/ML Community

[![Made with](https://img.shields.io/badge/Made%20with-React%20%2B%20FastAPI%20%2B%20Gemini%20%2B%20RAGAS-black?style=flat-square)](https://github.com/charan-s108/rag-pipeline)

⭐ If you find this helpful, consider giving it a star!
