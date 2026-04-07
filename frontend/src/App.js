// ============================================================
// App.js — RAG Pipeline v2.0
// ============================================================

import React, { useState, useCallback } from "react";
import { font, colors } from "./styles/theme";
import SAMPLE_DOCUMENTS from "./data/sampleDocuments";
import { getTimestamp, delay } from "./utils/helpers";
import {
  uploadFile as apiUpload,
  chunkDocument,
  recommendStrategy,
  embedChunks,
  storeVectors,
  transformQuery,
  retrieveChunks,
  rerankChunks,
  generateAnswer as apiGenerate,
  generateAnswerStream,
  evaluateResponse,
  getStats,
  resetSession,
} from "./utils/api";

import PipelineSteps from "./components/PipelineSteps";
import PipelineConfig from "./components/PipelineConfig";
import HeroPage from "./components/HeroPage";
import IngestionStage from "./components/stages/IngestionStage";
import ChunkingStage from "./components/stages/ChunkingStage";
import EmbeddingStage from "./components/stages/EmbeddingStage";
import StoreStage from "./components/stages/StoreStage";
import RetrievalStage from "./components/stages/RetrievalStage";
import GenerateStage from "./components/stages/GenerateStage";
import DashboardStage from "./components/stages/DashboardStage";

// Default config — all optional features off
const DEFAULT_CONFIG = {
  queryTransform:   false,
  deduplicate:      false,
  rerank:           false,
  rerankLLM:        false,
  streaming:        false,
  chunkQuality:     false,
  semanticChunking: false,
  evaluate:         false,
};

function App() {
  // ── Hero page ────────────────────────────────────────────────
  const [showHero, setShowHero] = useState(true);

  // ── Navigation ───────────────────────────────────────────────
  const [activeStep, setActiveStep] = useState(0);
  const [highestUnlocked, setHighestUnlocked] = useState(0);
  const [completedSteps, setCompletedSteps] = useState([]);
  const [isProcessing, setIsProcessing] = useState(false);

  // ── Pipeline config (optional features) ─────────────────────
  const [config, setConfig] = useState(DEFAULT_CONFIG);

  // ── Stage 01: Ingestion ──────────────────────────────────────
  const [documents, setDocuments] = useState({});
  const [logs, setLogs] = useState([
    { time: getTimestamp(), text: "Awaiting documents...", color: colors.textDim },
  ]);

  // ── Stage 02: Chunking ───────────────────────────────────────
  const [chunkSize, setChunkSize] = useState(256);
  const [overlap, setOverlap] = useState(50);
  const [selectedDoc, setSelectedDoc] = useState("");
  const [chunks, setChunks] = useState([]);
  const [strategy, setStrategy] = useState("fixed_boundary");
  const [recommendation, setRecommendation] = useState(null);
  const [isRecommending, setIsRecommending] = useState(false);

  // ── Stage 03: Embedding ──────────────────────────────────────
  const [embeddings, setEmbeddings] = useState([]);
  const [embedLogs, setEmbedLogs] = useState([
    { time: getTimestamp(), text: "Awaiting chunks...", color: colors.textDim },
  ]);

  // ── Stage 04: Store ──────────────────────────────────────────
  const [vectors, setVectors] = useState([]);

  // ── Stage 05: Retrieval ──────────────────────────────────────
  const [query, setQuery] = useState("");
  const [retrievalLogs, setRetrievalLogs] = useState([
    { time: getTimestamp(), text: "Enter a query to search...", color: colors.textDim },
  ]);
  const [retrievedChunks, setRetrievedChunks] = useState([]);
  const [maxVectorScore, setMaxVectorScore] = useState(1.0);
  const [transformResult, setTransformResult] = useState(null);
  const [rerankResult, setRerankResult] = useState(null);
  const [latencies, setLatencies] = useState({});

  // ── Stage 06: Generate ───────────────────────────────────────
  const [generatedResponse, setGeneratedResponse] = useState("");
  const [genMeta, setGenMeta] = useState(null);
  const [isGenerating, setIsGenerating] = useState(false);
  const [evaluation, setEvaluation] = useState(null);
  const [isEvaluating, setIsEvaluating] = useState(false);

  // ── Stage 07: Dashboard ──────────────────────────────────────
  const [dashData, setDashData] = useState(null);
  const [statsData, setStatsData] = useState(null);

  // ── Helpers ──────────────────────────────────────────────────
  const addLog = useCallback((setter, text, color = colors.text) => {
    setter((prev) => [...prev, { time: getTimestamp(), text, color }]);
  }, []);

  const completeStep = (step) => {
    setCompletedSteps((prev) => [...new Set([...prev, step])]);
    setHighestUnlocked((prev) => Math.max(prev, step + 1));
  };

  const goToNextStage = () => {
    const next = Math.min(activeStep + 1, 6);
    if (next <= highestUnlocked) setActiveStep(next);
  };

  // ── Stage 01 — Ingestion ─────────────────────────────────────
  const loadSampleData = async () => {
    if (isProcessing) return;
    setIsProcessing(true);
    const t0 = performance.now();
    addLog(setLogs, "Loading sample documents...", colors.green);
    await delay(300);
    const docsWithIds = {};
    for (const [name, doc] of Object.entries(SAMPLE_DOCUMENTS)) {
      addLog(setLogs, `Ingesting: ${name}`, colors.text);
      await delay(250);
      docsWithIds[name] = { ...doc, doc_id: name, text: doc.content };
      addLog(setLogs, `  ${doc.size} chars · ${doc.lines} lines`, colors.cyan);
      await delay(150);
    }
    setDocuments(docsWithIds);
    const elapsed = Math.round(performance.now() - t0);
    setLatencies((prev) => ({ ...prev, ingest: elapsed }));
    addLog(setLogs, `Loaded ${Object.keys(docsWithIds).length} sample documents`, colors.green);
    addLog(setLogs, `  Latency: ${elapsed}ms`, colors.textMuted);
    addLog(setLogs, "——", colors.textMuted);
    completeStep(0);
    setIsProcessing(false);
  };

  const handleFileUpload = async (file) => {
    if (isProcessing) return;
    setIsProcessing(true);
    addLog(setLogs, `Uploading: ${file.name}`, colors.blue);
    try {
      const result = await apiUpload(file);
      const doc = {
        name: result.filename,
        doc_id: result.doc_id,
        text: result.text,
        content: result.text,
        size: result.metadata.char_count,
        lines: result.metadata.lines || 0,
        metadata: result.metadata,
      };
      setDocuments((prev) => ({ ...prev, [result.filename]: doc }));
      addLog(setLogs, `  Parsed: ${doc.size} chars · ${doc.lines} lines`, colors.cyan);
      if (result.metadata?.extraction_strategy) {
        const s = result.metadata.extraction_strategy;
        addLog(setLogs, `  Extraction: ${s}`, colors.textDim);
      }
      addLog(setLogs, `  doc_id: ${result.doc_id}`, colors.textDim);
      if (result.latency_ms) {
        addLog(setLogs, `  Latency: ${result.latency_ms}ms`, colors.textMuted);
        setLatencies((prev) => ({ ...prev, ingest: result.latency_ms }));
      }
      completeStep(0);
    } catch (err) {
      addLog(setLogs, `Error: ${err.message}`, colors.red);
    }
    setIsProcessing(false);
  };

  // ── Stage 02 — Chunking ──────────────────────────────────────
  const handleSelectDoc = async (docName) => {
    setSelectedDoc(docName);
    setRecommendation(null);
    if (!docName) return;
    const doc = documents[docName];
    if (!doc) return;
    setIsRecommending(true);
    try {
      const result = await recommendStrategy(doc.text || doc.content || "");
      setRecommendation(result);
      setStrategy(result.recommended);
    } catch (_) {}
    setIsRecommending(false);
  };

  const runChunking = async () => {
    if (!selectedDoc || isProcessing) return;
    setIsProcessing(true);
    const doc = documents[selectedDoc];
    const text = doc.text || doc.content || "";
    const docId = doc.doc_id || selectedDoc;
    try {
      const result = await chunkDocument(
        docId, text, chunkSize, overlap, strategy, config.chunkQuality
      );
      setChunks(result.chunks.map((c) => ({ ...c, source: selectedDoc })));
      setLatencies((prev) => ({ ...prev, chunk: result.latency_ms }));
      completeStep(1);
    } catch (err) {
      alert(`Chunking failed: ${err.message}`);
    }
    setIsProcessing(false);
  };

  // ── Stage 03+04 — Embed + Store ──────────────────────────────
  const generateEmbeddings = async () => {
    if (chunks.length === 0 || isProcessing) return;
    setIsProcessing(true);
    setEmbedLogs([]);
    const doc = documents[selectedDoc] || {};
    const docId = doc.doc_id || selectedDoc;

    addLog(setEmbedLogs, `Embedding ${chunks.length} chunks via Gemini...`, colors.green);
    addLog(setEmbedLogs, "Dimensions: 3072", colors.text);
    addLog(setEmbedLogs, "——", colors.textMuted);

    let embedData;
    try {
      embedData = await embedChunks(docId, chunks);
      addLog(setEmbedLogs, `  Received ${embedData.count} embeddings`, colors.cyan);
      setLatencies((prev) => ({ ...prev, embed: embedData.latency_ms }));

      for (let i = 0; i < Math.min(chunks.length, 5); i++) {
        const preview = (embedData.embeddings_preview[i] || [])
          .slice(0, 5).map((v) => v.toFixed(4)).join(", ");
        addLog(setEmbedLogs, `  ${chunks[i].id}: [${preview}, ... (${embedData.dims} dims)]`, colors.cyan);
        await delay(80);
      }
      if (chunks.length > 5)
        addLog(setEmbedLogs, `  ... (${chunks.length - 5} more)`, colors.textMuted);
    } catch (err) {
      addLog(setEmbedLogs, `Error: ${err.message}`, colors.red);
      setIsProcessing(false);
      return;
    }

    setEmbeddings(chunks.map((c, i) => ({
      chunkId: c.id,
      embedding: embedData.embeddings_preview[i] || [],
      source: selectedDoc,
    })));
    completeStep(2);

    addLog(setEmbedLogs, "——", colors.textMuted);
    addLog(setEmbedLogs, "Storing vectors in Qdrant...", colors.purple);

    try {
      const storeData = await storeVectors(docId, chunks, embedData.full_embeddings);
      addLog(setEmbedLogs, `  Stored ${storeData.vectors_stored} vectors`, colors.cyan);
      addLog(setEmbedLogs, `  Total in collection: ${storeData.total_vectors}`, colors.cyan);
      addLog(setEmbedLogs, "——", colors.textMuted);
      addLog(setEmbedLogs, `Done! ${embedData.count} × ${embedData.dims} dims`, colors.green);
      if (storeData.latency_ms)
        setLatencies((prev) => ({ ...prev, store: storeData.latency_ms }));
    } catch (err) {
      addLog(setEmbedLogs, `Store error: ${err.message}`, colors.red);
    }

    setVectors(chunks.map((c) => ({
      id: `vector_${Math.random().toString(36).slice(2, 10)}`,
      document: selectedDoc, chunk: c.id,
      dims: embedData.dims, text: c.text,
    })));
    setTimeout(() => completeStep(3), 400);
    setIsProcessing(false);
  };

  // ── Stage 05 — Retrieval ─────────────────────────────────────
  const runSearch = async (q) => {
    const searchQuery = (q || query).trim();
    if (!searchQuery || isProcessing) return;
    setIsProcessing(true);
    setRetrievalLogs([]);
    setRetrievedChunks([]);
    setTransformResult(null);
    setRerankResult(null);

    addLog(setRetrievalLogs, `Query: "${searchQuery}"`, colors.text);
    addLog(setRetrievalLogs, `Mode: hybrid (vector + BM25 → RRF)`, colors.text);
    if (config.deduplicate) addLog(setRetrievalLogs, "Deduplication: ON", colors.cyan);
    addLog(setRetrievalLogs, "——", colors.textMuted);

    let effectiveQuery = searchQuery;

    // Optional: HyDE query transformation
    if (config.queryTransform) {
      try {
        addLog(setRetrievalLogs, "Transforming query with HyDE...", colors.purple);
        const tr = await transformQuery(searchQuery);
        setTransformResult(tr);
        effectiveQuery = tr.hypothetical;
        addLog(setRetrievalLogs, `  Hypothetical: "${tr.hypothetical.slice(0, 80)}..."`, colors.purple);
        addLog(setRetrievalLogs, `  Transform latency: ${tr.latency_ms}ms`, colors.textMuted);
        addLog(setRetrievalLogs, "——", colors.textMuted);
      } catch (err) {
        addLog(setRetrievalLogs, `  Transform failed, using original: ${err.message}`, colors.yellow);
      }
    }

    try {
      addLog(setRetrievalLogs, "Encoding query...", colors.blue);
      const result = await retrieveChunks(
        searchQuery,
        5,
        config.deduplicate,
        config.queryTransform ? effectiveQuery : null
      );

      const preview = (result.query_embedding_preview || [])
        .slice(0, 4).map((v) => v.toFixed(4)).join(", ");
      addLog(setRetrievalLogs, `  [${preview}, ... (${result.query_embedding_dims} dims)]`, colors.cyan);
      addLog(setRetrievalLogs, "Running vector search in Qdrant...", colors.text);
      addLog(setRetrievalLogs, "Running BM25 keyword search...", colors.text);
      addLog(setRetrievalLogs, "Fusing with Reciprocal Rank Fusion...", colors.text);

      const mvs = result.max_vector_score ?? 1.0;
      setMaxVectorScore(mvs);
      setLatencies((prev) => ({ ...prev, retrieve: result.latency_ms }));

      const relColor = result.is_relevant ? colors.green : colors.yellow;
      addLog(setRetrievalLogs, `Found ${result.results.length} results`, colors.green);
      if (result.dedup_removed > 0)
        addLog(setRetrievalLogs, `  Deduped: removed ${result.dedup_removed} duplicate(s)`, colors.cyan);
      addLog(setRetrievalLogs,
        `Max cosine: ${mvs.toFixed(4)} — ${result.is_relevant ? "RELEVANT ✓" : "LOW RELEVANCE ⚠"}`,
        relColor);
      addLog(setRetrievalLogs, `Retrieval latency: ${result.latency_ms}ms`, colors.textMuted);
      addLog(setRetrievalLogs, "——", colors.textMuted);

      let finalResults = result.results;

      // Optional: reranking
      if (config.rerank || config.rerankLLM) {
        const method = config.rerankLLM ? "llm" : "vector_score";
        addLog(setRetrievalLogs, `Reranking with method: ${method}...`, colors.orange);
        try {
          const rr = await rerankChunks(searchQuery, finalResults, method);
          setRerankResult(rr);
          finalResults = rr.chunks;
          addLog(setRetrievalLogs, `  Rerank latency: ${rr.latency_ms}ms`, colors.textMuted);
        } catch (err) {
          addLog(setRetrievalLogs, `  Rerank failed: ${err.message}`, colors.yellow);
        }
        addLog(setRetrievalLogs, "——", colors.textMuted);
      }

      finalResults.forEach((r, i) => {
        addLog(setRetrievalLogs,
          `#${i + 1}: score=${r.score?.toFixed(4)} | ${r.doc_id} | ${r.retrieval_method}`,
          colors.text);
      });
      addLog(setRetrievalLogs, "——", colors.textMuted);
      addLog(setRetrievalLogs, "Search complete!", colors.green);

      setRetrievedChunks(finalResults.map((r) => ({
        id: r.chunk_id, chunk: r.chunk_id,
        document: r.doc_id, text: r.text,
        score: r.score, retrieval_method: r.retrieval_method,
        vector_score: r.vector_score,
        rerank_position: r.rerank_position,
      })));
      completeStep(4);
    } catch (err) {
      addLog(setRetrievalLogs, `Error: ${err.message}`, colors.red);
    }

    setIsProcessing(false);
  };

  // ── Stage 06 — Generation ────────────────────────────────────
  const generateAnswer = async () => {
    if (retrievedChunks.length === 0 || isGenerating) return;
    setIsGenerating(true);
    setGeneratedResponse("");
    setGenMeta(null);
    setEvaluation(null);

    try {
      if (config.streaming) {
        // True SSE streaming
        let fullText = "";
        await generateAnswerStream(query, retrievedChunks, maxVectorScore, (token) => {
          fullText += token;
          setGeneratedResponse(fullText);
        });
        if (!fullText) throw new Error("Streaming returned no content. Check backend logs.");
        // Streaming doesn't return metadata — estimate tokens (~4 chars per token)
        const streamCitations = [...fullText.matchAll(/\[(\d+)\]/g)].map(m => parseInt(m[1]));
        const contextChars = retrievedChunks.reduce((sum, c) => sum + (c.text?.length || 0), 0);
        const estTokensIn  = Math.round((query.length + contextChars) / 4);
        const estTokensOut = Math.round(fullText.length / 4);
        setGenMeta({
          confidence: Math.min(97, Math.round((55 + streamCitations.length * 10))),
          tokensIn: estTokensIn,
          tokensOut: estTokensOut,
          citations: new Set(streamCitations).size,
          isRelevant: true, model: "gemini-2.5-flash",
        });
        completeStep(5);
      } else {
        const result = await apiGenerate(query, retrievedChunks, maxVectorScore);
        // Typewriter effect
        const text = result.response;
        for (let i = 0; i <= text.length; i += 4) {
          setGeneratedResponse(text.slice(0, i));
          await delay(8);
        }
        setGeneratedResponse(text);
        setGenMeta({
          confidence: Math.round(result.confidence * 100),
          tokensIn: result.tokens_in,
          tokensOut: result.tokens_out,
          citations: result.citations.length,
          isRelevant: result.is_relevant,
          model: result.model,
          latency_ms: result.latency_ms,
        });
        setLatencies((prev) => ({ ...prev, generate: result.latency_ms }));
        completeStep(5);
      }
    } catch (err) {
      setGeneratedResponse(`Error: ${err.message}`);
    }

    setIsGenerating(false);
  };

  // Optional LLM-as-a-Judge evaluation (triggered separately)
  const runEvaluation = async () => {
    if (!generatedResponse || !query || isEvaluating) return;
    setIsEvaluating(true);
    try {
      const result = await evaluateResponse(query, generatedResponse, retrievedChunks);
      setEvaluation(result);
      setLatencies((prev) => ({ ...prev, evaluate: result.latency_ms }));
    } catch (err) {
      setEvaluation({ error: err.message });
    }
    setIsEvaluating(false);
  };

  // ── Stage 07 — Dashboard ─────────────────────────────────────
  const loadDashboard = async () => {
    try {
      const stats = await getStats();
      setStatsData(stats);
      setDashData({
        totalDocs: stats.documents, totalChunks: stats.chunks,
        totalVectors: stats.vectors, avgChunkSize: chunkSize,
        embeddingDims: stats.dims, indexType: stats.index_algorithm,
        queriesRun: stats.queries_run, avgLatency: "~50ms",
      });
    } catch (err) {
      setDashData({
        totalDocs: Object.keys(documents).length, totalChunks: chunks.length,
        totalVectors: vectors.length, avgChunkSize: chunkSize,
        embeddingDims: 3072, indexType: "HNSW", queriesRun: 0, avgLatency: "—",
      });
    }
    completeStep(6);
  };

  // ── Reset ────────────────────────────────────────────────────
  const resetAll = async () => {
    resetSession().catch(() => {});
    setActiveStep(0); setHighestUnlocked(0); setCompletedSteps([]);
    setDocuments({});
    setLogs([{ time: getTimestamp(), text: "Awaiting documents...", color: colors.textDim }]);
    setChunks([]); setSelectedDoc(""); setStrategy("fixed_boundary"); setRecommendation(null);
    setEmbeddings([]);
    setEmbedLogs([{ time: getTimestamp(), text: "Awaiting chunks...", color: colors.textDim }]);
    setVectors([]); setQuery("");
    setRetrievalLogs([{ time: getTimestamp(), text: "Enter a query to search...", color: colors.textDim }]);
    setRetrievedChunks([]); setMaxVectorScore(1.0);
    setTransformResult(null); setRerankResult(null); setLatencies({});
    setGeneratedResponse(""); setGenMeta(null); setEvaluation(null);
    setDashData(null); setStatsData(null);
    setIsProcessing(false); setIsGenerating(false); setIsEvaluating(false);
  };

  // ── Stage router ─────────────────────────────────────────────
  const renderStage = () => {
    switch (activeStep) {
      case 0: return (
        <IngestionStage documents={documents} logs={logs}
          onFileUpload={handleFileUpload} isProcessing={isProcessing}
          latency={latencies.ingest} />
      );
      case 1: return (
        <ChunkingStage
          documents={documents} chunkSize={chunkSize} setChunkSize={setChunkSize}
          overlap={overlap} setOverlap={setOverlap}
          selectedDoc={selectedDoc} setSelectedDoc={handleSelectDoc}
          chunks={chunks} onRunChunking={runChunking} isProcessing={isProcessing}
          strategy={strategy} setStrategy={setStrategy}
          recommendation={recommendation} isRecommending={isRecommending}
          showQuality={config.chunkQuality}
          showSemantic={config.semanticChunking}
          latency={latencies.chunk}
        />
      );
      case 2: return (
        <EmbeddingStage
          chunks={chunks} embeddings={embeddings} embedLogs={embedLogs}
          onGenerateEmbeddings={generateEmbeddings} isProcessing={isProcessing}
          latency={latencies.embed}
        />
      );
      case 3: return (
        <StoreStage documents={documents} chunks={chunks} vectors={vectors}
          latency={latencies.store} />
      );
      case 4: return (
        <RetrievalStage
          query={query} setQuery={setQuery} onSearch={runSearch}
          retrievalLogs={retrievalLogs} retrievedChunks={retrievedChunks}
          isProcessing={isProcessing}
          transformResult={transformResult} rerankResult={rerankResult}
          latency={latencies.retrieve} config={config}
        />
      );
      case 5: return (
        <GenerateStage
          retrievedChunks={retrievedChunks} generatedResponse={generatedResponse}
          genMeta={genMeta} isGenerating={isGenerating} onGenerate={generateAnswer}
          evaluation={evaluation} isEvaluating={isEvaluating}
          onEvaluate={config.evaluate ? runEvaluation : null}
          latency={latencies.generate} config={config}
        />
      );
      case 6: return (
        <DashboardStage dashData={dashData} genMeta={genMeta}
          chunkSize={chunkSize} overlap={overlap}
          onLoadDashboard={loadDashboard} statsData={statsData}
          latencies={latencies} config={config}
        />
      );
      default: return null;
    }
  };

  if (showHero) return <HeroPage onStart={() => setShowHero(false)} />;

  return (
    <div style={{ background: colors.bg, minHeight: "100vh", color: colors.text, fontFamily: font }}>
      {/* HEADER */}
      <div style={{
        borderBottom: `1px solid ${colors.border}`, padding: "12px 24px",
        display: "flex", alignItems: "center", justifyContent: "space-between",
        background: `${colors.bgCard}90`, backdropFilter: "blur(10px)",
        position: "sticky", top: 0, zIndex: 100,
      }}>
        <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
          <span style={{ color: colors.green, fontSize: 18, fontWeight: 800 }}>&gt;_</span>
          <span style={{ fontSize: 18, fontWeight: 800, letterSpacing: 1 }}>RAG Pipeline</span>
          <span style={{ background: colors.border, padding: "2px 10px", borderRadius: 4, fontSize: 11, color: colors.textMuted }}>
            v2.1.0
          </span>
        </div>
        <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
          <button onClick={() => setShowHero(true)}
            style={{
              fontFamily: font, fontSize: 12, background: "transparent",
              color: colors.textMuted, border: `1px solid ${colors.border}`,
              borderRadius: 6, padding: "6px 14px", cursor: "pointer",
            }}>
            ⌂ Home
          </button>
          <PipelineConfig config={config} setConfig={setConfig} />
          <button onClick={loadSampleData}
            disabled={Object.keys(documents).length > 0 || isProcessing}
            style={{
              fontFamily: font, fontSize: 12, background: `${colors.blue}20`,
              color: colors.blue, border: `1px solid ${colors.blue}40`,
              borderRadius: 6, padding: "6px 16px",
              cursor: Object.keys(documents).length === 0 ? "pointer" : "not-allowed",
              opacity: Object.keys(documents).length === 0 ? 1 : 0.4, fontWeight: 600,
            }}>
            Load Sample Data
          </button>
          <button onClick={resetAll}
            style={{
              fontFamily: font, fontSize: 12, background: `${colors.red}20`,
              color: colors.red, border: `1px solid ${colors.red}40`,
              borderRadius: 6, padding: "6px 16px", cursor: "pointer", fontWeight: 600,
            }}>
            Reset
          </button>
          <div style={{
            display: "flex", alignItems: "center", gap: 6,
            background: `${colors.green}15`, border: `1px solid ${colors.green}30`,
            borderRadius: 6, padding: "6px 12px",
          }}>
            <div style={{ width: 8, height: 8, borderRadius: "50%", background: colors.green, boxShadow: `0 0 8px ${colors.green}` }} />
            <span style={{ fontFamily: font, fontSize: 11, color: colors.green }}>Ready</span>
          </div>
        </div>
      </div>

      {/* PIPELINE TABS */}
      <div style={{ padding: "12px 24px", borderBottom: `1px solid ${colors.border}` }}>
        <PipelineSteps activeStep={activeStep} completedSteps={completedSteps}
          highestUnlocked={highestUnlocked} onStepClick={(i) => setActiveStep(i)} />
      </div>

      {/* STAGE CONTENT */}
      <div style={{ padding: 24, maxWidth: 1200, margin: "0 auto" }}>
        {renderStage()}

        {/* NAVIGATION */}
        <div style={{
          display: "flex", justifyContent: "space-between", alignItems: "center",
          marginTop: 32, paddingTop: 20, borderTop: `1px solid ${colors.border}`,
        }}>
          {activeStep > 0 ? (
            <button onClick={() => setActiveStep((p) => Math.max(p - 1, 0))}
              style={{
                fontFamily: font, fontSize: 13, background: "transparent",
                color: colors.textDim, border: `1px solid ${colors.border}`,
                borderRadius: 6, padding: "8px 20px", cursor: "pointer", fontWeight: 600,
              }}>
              ← Previous Stage
            </button>
          ) : <div />}

          <div style={{ fontFamily: font, fontSize: 11, color: colors.textMuted }}>
            {completedSteps.includes(activeStep)
              ? `✓ Stage ${String(activeStep + 1).padStart(2, "0")} completed`
              : `● Stage ${String(activeStep + 1).padStart(2, "0")} in progress`}
          </div>

          {activeStep < highestUnlocked && activeStep < 6 ? (
            <button onClick={goToNextStage}
              style={{
                fontFamily: font, fontSize: 13, background: `${colors.green}20`,
                color: colors.green, border: `1px solid ${colors.green}40`,
                borderRadius: 6, padding: "8px 20px", cursor: "pointer", fontWeight: 600,
              }}>
              Next Stage →
            </button>
          ) : <div />}
        </div>
      </div>
    </div>
  );
}

export default App;
