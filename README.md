# 🔗 **RAG Pipeline** — Interactive Retrieval-Augmented Generation Demo

> ***A fully interactive demo application that visualizes every stage of a RAG pipeline — from document ingestion to grounded generation with citations. Built with React, fake embeddings and cosine similarity to showcase how production RAG systems work under the hood.***

[![React](https://img.shields.io/badge/React-18-61DAFB?style=for-the-badge&logo=react)](https://react.dev)
[![JavaScript](https://img.shields.io/badge/JavaScript-ES6+-F7DF1E?style=for-the-badge&logo=javascript)](https://developer.mozilla.org/en-US/docs/Web/JavaScript)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Active-brightgreen?style=for-the-badge)](https://github.com/charan-s108/rag-pipeline)

---

## 🎯 What is this project?

This project is a **fully client-side, interactive RAG (Retrieval-Augmented Generation) pipeline demo** that walks through every stage of how RAG works — no backend, no API keys, no external dependencies. Everything runs in your browser.

📄 **Ingests** sample documents with real-time terminal logging  
✂️ **Chunks** text with configurable chunk size and overlap sliders  
🧮 **Generates** fake 384-dimensional embeddings with a visual heatmap matrix  
💾 **Stores** vectors in a simulated HNSW index with a full table view  
🔍 **Retrieves** relevant chunks using cosine similarity search  
🤖 **Generates** grounded responses with inline citation markers  
📊 **Displays** a dashboard with pipeline configuration and performance metrics

Perfect for **students, educators and developers** who want to understand how RAG pipelines work before building a real one.

---

## 🎥 **Demo**

![RAG Pipeline Demo](public/rag-pipeline-demo.gif)

---

## ⚡ Tech Stack

| Component | Tool | Purpose |
| --- | --- | --- |
| Frontend Framework | React 18 | Component-based UI |
| Styling | Inline CSS + CSS Variables | Dark terminal aesthetic |
| Typography | JetBrains Mono | Monospace terminal font |
| State Management | React Hooks (useState, useEffect, useCallback) | Pipeline state coordination |
| Embeddings | Fake 384-dim vectors (Math.random) | Simulated all-MiniLM-L6-v2 |
| Similarity Search | Cosine similarity (custom implementation) | Vector retrieval |
| Build Tool | Create React App | Zero-config bundling |

---

## 🔗 Pipeline Stages

The 7-stage pipeline mirrors a production RAG system:

```
1️⃣  INGEST
    └─ Load 3 sample documents (ML basics, RAG architecture, vector databases)
    └─ Terminal shows processing logs with character/line counts

2️⃣  CHUNK
    └─ Select a document from the dropdown
    └─ Adjust chunk size (64–512 chars) and overlap (0–128 chars)
    └─ Click "Run Chunking" → see generated chunks with IDs

3️⃣  EMBED
    └─ Click "Generate Embeddings" → fake 384-dim vectors for each chunk
    └─ Terminal logs each embedding with vector preview
    └─ Heatmap matrix visualizes embedding values (-1.0 red → +1.0 green)

4️⃣  STORE
    └─ Auto-populates after embedding generation
    └─ Shows document count, chunk count, vector count
    └─ HNSW index config (algorithm, metric, efConstruction)
    └─ Full indexed vectors table (ID, document, chunk, dimensions)

5️⃣  RETRIEVE
    └─ Enter a query or click a suggestion pill
    └─ Terminal logs: query embedding → vector scan → cosine similarity → ranked results
    └─ Right panel shows retrieved chunks with scores and source info

6️⃣  GENERATE
    └─ Click "Generate Response" → typewriter effect with inline [1] [2] [3] citations
    └─ Shows confidence bar, token counts, citation count
    └─ Left panel displays the retrieved context chunks used for generation

7️⃣  DASHBOARD
    └─ Pipeline configuration summary (chunk size, overlap, model, algorithm)
    └─ Performance metrics (latency, index size, confidence, queries executed)
```

---

## 🚀 Quick Start

### Prerequisites

- Node.js 16+
- npm or yarn

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/charan-s108/rag-pipeline.git
cd rag-pipeline

# 2. Install dependencies
npm install

# 3. Start the development server
npm start

# 4. Open browser
open http://localhost:3000
```

### Usage Workflow

```
1. Click "Load Sample Data" → 3 documents ingested with terminal logs
2. Pipeline moves to Chunk stage → select a document, adjust sliders, click "Run Chunking"
3. Move to Embed stage → click "Generate Embeddings" → see heatmap + logs
4. Store stage auto-populates → review indexed vectors table
5. Retrieve stage → type a query or click a suggestion → see ranked results
6. Generate stage → click "Generate Response" → typewriter output with citations
7. Dashboard → review full pipeline metrics
```

### Build for Production

```bash
npm run build
# Output in /build — ready to deploy to Vercel, Netlify or any static host
```

---

## 🧠 How It Works (Under the Hood)

This is a **demo application** — no real ML models are running. Here's what's simulated:

| Component | Real System | This Demo |
| --- | --- | --- |
| Embedding Model | all-MiniLM-L6-v2 (384 dims) | `Math.random() * 2 - 1` for each dimension |
| Vector Database | Pinecone / ChromaDB / Qdrant | JavaScript array with cosine similarity |
| Similarity Search | HNSW approximate nearest neighbor | Brute-force cosine similarity on all vectors |
| LLM Generation | Claude 3.5 Sonnet API call | Hardcoded response with typewriter animation |
| Citations | LLM-generated source references | Pre-mapped citation indices |

The goal is to **visualize the flow**, not replicate the computation.

---

## 📦 Dependencies

```json
{
  "react": "^18.2.0",
  "react-dom": "^18.2.0",
  "react-scripts": "5.0.1"
}
```

Zero external dependencies beyond React. No Tailwind, no UI libraries, no state management libraries.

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

**Charan**  
🔗 [GitHub](https://github.com/charan-s108) | 💼 [LinkedIn](https://linkedin.com/in/charan-s108) | 📧 [charansrinivas108@gmail.com](mailto:charansrinivas108@gmail.com)

---

### 🎉 Built with ❤️ for the AI/ML Community

[![Made with](https://img.shields.io/badge/Made%20with-React%20%2B%20Cosine%20Similarity%20%2B%20Fake%20Embeddings-black?style=flat-square)](https://github.com/charan-s108/rag-pipeline)

⭐ If you find this helpful, consider giving it a star!
