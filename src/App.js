// ============================================================
// App.js — Main RAG Pipeline orchestrator
//
// KEY FIXES:
// 1. Navigation: activeStep (what you're viewing) is separate from
//    highestUnlocked (furthest stage reached). Users can click any
//    completed/unlocked tab to revisit it freely.
// 2. Retrieval: uses keyword-based relevance scoring instead of
//    random cosine similarity, so results actually match the query.
// 3. Generation: dynamically builds response from the actual
//    retrieved chunk content with proper citations.
// ============================================================

import React, { useState, useEffect, useCallback } from "react";
import { font, colors } from "./styles/theme";
import SAMPLE_DOCUMENTS from "./data/sampleDocuments";
import {
  generateId,
  getTimestamp,
  chunkText,
  generateFakeEmbedding,
  keywordRelevance,
  buildGroundedResponse,
  delay,
} from "./utils/helpers";

import PipelineSteps from "./components/PipelineSteps";
import IngestionStage from "./components/stages/IngestionStage";
import ChunkingStage from "./components/stages/ChunkingStage";
import EmbeddingStage from "./components/stages/EmbeddingStage";
import StoreStage from "./components/stages/StoreStage";
import RetrievalStage from "./components/stages/RetrievalStage";
import GenerateStage from "./components/stages/GenerateStage";
import DashboardStage from "./components/stages/DashboardStage";

function App() {
  // ---- Pipeline navigation ----
  // activeStep    = which tab the user is currently VIEWING
  // highestUnlocked = the furthest stage the user has unlocked
  // completedSteps  = which stages have their action completed
  const [activeStep, setActiveStep] = useState(0);
  const [highestUnlocked, setHighestUnlocked] = useState(0);
  const [completedSteps, setCompletedSteps] = useState([]);
  const [isProcessing, setIsProcessing] = useState(false);

  // ---- Stage 01: Ingestion ----
  const [documents, setDocuments] = useState({});
  const [logs, setLogs] = useState([
    { time: getTimestamp(), text: "Awaiting documents...", color: colors.textDim },
  ]);

  // ---- Stage 02: Chunking ----
  const [chunkSize, setChunkSize] = useState(256);
  const [overlap, setOverlap] = useState(50);
  const [selectedDoc, setSelectedDoc] = useState("");
  const [chunks, setChunks] = useState([]);

  // ---- Stage 03: Embedding ----
  const [embeddings, setEmbeddings] = useState([]);
  const [embedLogs, setEmbedLogs] = useState([
    { time: getTimestamp(), text: "Awaiting chunks...", color: colors.textDim },
  ]);

  // ---- Stage 04: Store ----
  const [vectors, setVectors] = useState([]);

  // ---- Stage 05: Retrieval ----
  const [query, setQuery] = useState("");
  const [retrievalLogs, setRetrievalLogs] = useState([
    { time: getTimestamp(), text: "Enter a query to search...", color: colors.textDim },
  ]);
  const [retrievedChunks, setRetrievedChunks] = useState([]);

  // ---- Stage 06: Generate ----
  const [generatedResponse, setGeneratedResponse] = useState("");
  const [genMeta, setGenMeta] = useState(null);
  const [isGenerating, setIsGenerating] = useState(false);

  // ---- Stage 07: Dashboard ----
  const [dashData, setDashData] = useState(null);

  // ============================================================
  // Helpers
  // ============================================================

  const addLog = useCallback((setter, text, color = colors.text) => {
    setter((prev) => [...prev, { time: getTimestamp(), text, color }]);
  }, []);

  /**
   * Mark a step as completed and unlock the next step.
   * DOES NOT auto-navigate — the user stays on their current tab
   * and can click "Next Stage →" or click the unlocked tab manually.
   */
  const completeStep = (step) => {
    setCompletedSteps((prev) => [...new Set([...prev, step])]);
    setHighestUnlocked((prev) => Math.max(prev, step + 1));
  };

  /**
   * Navigate to next unlocked stage
   */
  const goToNextStage = () => {
    const next = Math.min(activeStep + 1, 6);
    if (next <= highestUnlocked) {
      setActiveStep(next);
    }
  };

  // ============================================================
  // Stage 01 — Load Sample Data
  // ============================================================

  const loadSampleData = async () => {
    if (isProcessing) return;
    setIsProcessing(true);
    addLog(setLogs, "Loading sample documents...", colors.green);
    await delay(400);

    for (const [name, doc] of Object.entries(SAMPLE_DOCUMENTS)) {
      addLog(setLogs, `Processing: ${name}`, colors.text);
      await delay(300);
      addLog(setLogs, `  Ingested: ${doc.size} chars, ${doc.lines} lines`, colors.cyan);
      await delay(200);
    }

    setDocuments(SAMPLE_DOCUMENTS);
    addLog(setLogs, "Loaded 3 sample documents", colors.green);
    addLog(setLogs, "——", colors.textMuted);
    completeStep(0);
    setIsProcessing(false);
  };

  // ============================================================
  // Stage 02 — Run Chunking
  // ============================================================

  const runChunking = async () => {
    if (!selectedDoc || isProcessing) return;
    setIsProcessing(true);

    const doc = documents[selectedDoc];
    const result = chunkText(doc.content, chunkSize, overlap);
    const newChunks = result.map((text, i) => ({
      id: `chunk_${String(i).padStart(3, "0")}`,
      text,
      source: selectedDoc,
      index: i,
    }));

    setChunks(newChunks);
    completeStep(1);
    setIsProcessing(false);
  };

  // ============================================================
  // Stage 03 — Generate Embeddings (+ auto-store in Stage 04)
  // ============================================================

  const generateEmbeddings = async () => {
    if (chunks.length === 0 || isProcessing) return;
    setIsProcessing(true);
    setEmbedLogs([]);

    addLog(setEmbedLogs, "Starting embedding generation...", colors.green);
    await delay(200);
    addLog(setEmbedLogs, "Model: all-MiniLM-L6-v2", colors.text);
    addLog(setEmbedLogs, "Dimensions: 384", colors.text);
    addLog(setEmbedLogs, `Chunks to process: ${chunks.length}`, colors.text);
    addLog(setEmbedLogs, "——", colors.textMuted);
    await delay(300);

    const newEmbeddings = [];
    for (let i = 0; i < chunks.length; i++) {
      const emb = generateFakeEmbedding(384);
      newEmbeddings.push({
        chunkId: chunks[i].id,
        embedding: emb,
        source: chunks[i].source,
      });

      addLog(setEmbedLogs, `Generating embedding for ${chunks[i].id}...`, colors.text);
      const preview = emb.slice(0, 5).map((v) => v.toFixed(4)).join(", ");
      addLog(setEmbedLogs, `  [${preview}, ...  (384 dims)]`, colors.cyan);
      await delay(150);
    }

    addLog(setEmbedLogs, "——", colors.textMuted);
    addLog(setEmbedLogs, `Generated ${newEmbeddings.length} embeddings`, colors.green);
    addLog(setEmbedLogs, `Total dimensions: ${newEmbeddings.length} × 384`, colors.green);

    setEmbeddings(newEmbeddings);
    completeStep(2);

    // Auto-store vectors (Stage 04 completes automatically)
    const vecs = newEmbeddings.map((e, i) => ({
      id: `vec_${generateId()}`,
      document: e.source,
      chunk: e.chunkId,
      dims: 384,
      embedding: e.embedding,
      text: chunks[i].text,
    }));
    setVectors(vecs);
    setTimeout(() => completeStep(3), 600);

    setIsProcessing(false);
  };

  // ============================================================
  // Stage 05 — Search (keyword-based relevance)
  // ============================================================

  const runSearch = async (q) => {
    const searchQuery = q || query;
    if (!searchQuery.trim() || vectors.length === 0 || isProcessing) return;
    setIsProcessing(true);
    setRetrievalLogs([]);
    setRetrievedChunks([]);

    addLog(setRetrievalLogs, `Query: "${searchQuery}"`, colors.text);
    addLog(setRetrievalLogs, "Top-K: 5", colors.text);
    addLog(setRetrievalLogs, "——", colors.textMuted);
    await delay(300);

    // Show a fake query embedding for the demo visual
    const queryEmb = generateFakeEmbedding(384);
    const preview = queryEmb.slice(0, 4).map((v) => v.toFixed(4)).join(", ");
    addLog(setRetrievalLogs, "Generating query embedding...", colors.text);
    addLog(setRetrievalLogs, `  [${preview}, ...  (384 dims)]`, colors.cyan);
    await delay(300);

    addLog(setRetrievalLogs, "Searching vector store...", colors.text);
    addLog(setRetrievalLogs, `  Scanned ${vectors.length} vectors`, colors.text);
    addLog(setRetrievalLogs, "  Computing cosine similarities...", colors.text);
    await delay(400);

    // ACTUAL RANKING: use keyword relevance instead of random cosine
    const results = vectors.map((v) => ({
      ...v,
      score: keywordRelevance(searchQuery, v.text),
    }));
    results.sort((a, b) => b.score - a.score);
    const top5 = results.slice(0, 5);

    addLog(setRetrievalLogs, `Found ${top5.length} results`, colors.green);
    addLog(setRetrievalLogs, "——", colors.textMuted);

    for (let i = 0; i < top5.length; i++) {
      addLog(
        setRetrievalLogs,
        `#${i + 1}: score=${top5[i].score.toFixed(4)} | ${top5[i].document}`,
        colors.text
      );
    }

    addLog(setRetrievalLogs, "——", colors.textMuted);
    const elapsed = Math.floor(Math.random() * 40 + 20);
    addLog(setRetrievalLogs, `Search complete! (${elapsed}ms)`, colors.green);

    setRetrievedChunks(top5);
    completeStep(4);
    setIsProcessing(false);
  };

  // ============================================================
  // Stage 06 — Generate (grounded from actual retrieved chunks)
  // ============================================================

  const generateAnswer = async () => {
    if (retrievedChunks.length === 0 || isGenerating) return;
    setIsGenerating(true);
    setGeneratedResponse("");
    setGenMeta(null);
    await delay(500);

    // Build response dynamically from retrieved chunk content
    const { response, citedIndices } = buildGroundedResponse(query, retrievedChunks);

    // Typewriter effect
    for (let i = 0; i < response.length; i += 3) {
      setGeneratedResponse(response.slice(0, i + 3));
      await delay(10);
    }

    setGeneratedResponse(response);

    const confidence = Math.min(
      95,
      Math.floor(citedIndices.length * 20 + Math.random() * 15 + 30)
    );
    const tokensIn = Math.floor(Math.random() * 200 + 300);
    const tokensOut = Math.floor(response.split(/\s+/).length * 1.3);
    setGenMeta({ confidence, tokensIn, tokensOut, citations: citedIndices.length });
    completeStep(5);
    setIsGenerating(false);
  };

  // ============================================================
  // Stage 07 — Dashboard
  // ============================================================

  const loadDashboard = () => {
    setDashData({
      totalDocs: Object.keys(documents).length,
      totalChunks: chunks.length,
      totalVectors: vectors.length,
      avgChunkSize:
        chunks.length > 0
          ? Math.round(chunks.reduce((a, c) => a + c.text.length, 0) / chunks.length)
          : 0,
      embeddingDims: 384,
      indexType: "HNSW",
      queriesRun: 1,
      avgLatency: Math.floor(Math.random() * 30 + 25) + "ms",
    });
    completeStep(6);
  };

  // ============================================================
  // Reset
  // ============================================================

  const resetAll = () => {
    setActiveStep(0);
    setHighestUnlocked(0);
    setCompletedSteps([]);
    setDocuments({});
    setLogs([{ time: getTimestamp(), text: "Awaiting documents...", color: colors.textDim }]);
    setChunks([]);
    setSelectedDoc("");
    setEmbeddings([]);
    setEmbedLogs([{ time: getTimestamp(), text: "Awaiting chunks...", color: colors.textDim }]);
    setVectors([]);
    setQuery("");
    setRetrievalLogs([
      { time: getTimestamp(), text: "Enter a query to search...", color: colors.textDim },
    ]);
    setRetrievedChunks([]);
    setGeneratedResponse("");
    setGenMeta(null);
    setDashData(null);
    setIsProcessing(false);
    setIsGenerating(false);
  };

  // ============================================================
  // Stage router — renders based on activeStep (what user is viewing)
  // ============================================================

  const renderStage = () => {
    switch (activeStep) {
      case 0:
        return <IngestionStage documents={documents} logs={logs} />;
      case 1:
        return (
          <ChunkingStage
            documents={documents}
            chunkSize={chunkSize}
            setChunkSize={setChunkSize}
            overlap={overlap}
            setOverlap={setOverlap}
            selectedDoc={selectedDoc}
            setSelectedDoc={setSelectedDoc}
            chunks={chunks}
            onRunChunking={runChunking}
            isProcessing={isProcessing}
          />
        );
      case 2:
        return (
          <EmbeddingStage
            chunks={chunks}
            embeddings={embeddings}
            embedLogs={embedLogs}
            onGenerateEmbeddings={generateEmbeddings}
            isProcessing={isProcessing}
          />
        );
      case 3:
        return <StoreStage documents={documents} chunks={chunks} vectors={vectors} />;
      case 4:
        return (
          <RetrievalStage
            query={query}
            setQuery={setQuery}
            onSearch={runSearch}
            retrievalLogs={retrievalLogs}
            retrievedChunks={retrievedChunks}
            isProcessing={isProcessing}
          />
        );
      case 5:
        return (
          <GenerateStage
            retrievedChunks={retrievedChunks}
            generatedResponse={generatedResponse}
            genMeta={genMeta}
            isGenerating={isGenerating}
            onGenerate={generateAnswer}
          />
        );
      case 6:
        return (
          <DashboardStage
            dashData={dashData}
            genMeta={genMeta}
            chunkSize={chunkSize}
            overlap={overlap}
            onLoadDashboard={loadDashboard}
          />
        );
      default:
        return null;
    }
  };

  // Can the user proceed to the next stage?
  const canGoNext = activeStep < highestUnlocked && activeStep < 6;
  const canGoPrev = activeStep > 0;

  // ============================================================
  // Render
  // ============================================================

  return (
    <div style={{ background: colors.bg, minHeight: "100vh", color: colors.text, fontFamily: font }}>
      {/* ---- HEADER ---- */}
      <div
        style={{
          borderBottom: `1px solid ${colors.border}`,
          padding: "12px 24px",
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          background: `${colors.bgCard}90`,
          backdropFilter: "blur(10px)",
          position: "sticky",
          top: 0,
          zIndex: 100,
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
          <span style={{ color: colors.green, fontSize: 18, fontWeight: 800 }}>&gt;_</span>
          <span style={{ fontSize: 18, fontWeight: 800, letterSpacing: 1 }}>RAG Pipeline</span>
          <span
            style={{
              background: colors.border,
              padding: "2px 10px",
              borderRadius: 4,
              fontSize: 11,
              color: colors.textMuted,
            }}
          >
            v1.0.0
          </span>
        </div>
        <div style={{ display: "flex", gap: 8 }}>
          <button
            onClick={loadSampleData}
            disabled={Object.keys(documents).length > 0 || isProcessing}
            style={{
              fontFamily: font,
              fontSize: 12,
              background: `${colors.blue}20`,
              color: colors.blue,
              border: `1px solid ${colors.blue}40`,
              borderRadius: 6,
              padding: "6px 16px",
              cursor: Object.keys(documents).length === 0 ? "pointer" : "not-allowed",
              opacity: Object.keys(documents).length === 0 ? 1 : 0.4,
              fontWeight: 600,
            }}
          >
            Load Sample Data
          </button>
          <button
            onClick={resetAll}
            style={{
              fontFamily: font,
              fontSize: 12,
              background: `${colors.red}20`,
              color: colors.red,
              border: `1px solid ${colors.red}40`,
              borderRadius: 6,
              padding: "6px 16px",
              cursor: "pointer",
              fontWeight: 600,
            }}
          >
            Reset
          </button>
          <div
            style={{
              display: "flex",
              alignItems: "center",
              gap: 6,
              background: `${colors.green}15`,
              border: `1px solid ${colors.green}30`,
              borderRadius: 6,
              padding: "6px 12px",
            }}
          >
            <div
              style={{
                width: 8,
                height: 8,
                borderRadius: "50%",
                background: colors.green,
                boxShadow: `0 0 8px ${colors.green}`,
              }}
            />
            <span style={{ fontFamily: font, fontSize: 11, color: colors.green }}>Ready</span>
          </div>
        </div>
      </div>

      {/* ---- PIPELINE PROGRESS (clickable tabs) ---- */}
      <div style={{ padding: "12px 24px", borderBottom: `1px solid ${colors.border}` }}>
        <PipelineSteps
          activeStep={activeStep}
          completedSteps={completedSteps}
          highestUnlocked={highestUnlocked}
          onStepClick={(i) => setActiveStep(i)}
        />
      </div>

      {/* ---- STAGE CONTENT ---- */}
      <div style={{ padding: 24, maxWidth: 1200, margin: "0 auto" }}>
        {renderStage()}

        {/* ---- NAVIGATION BUTTONS ---- */}
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            marginTop: 32,
            paddingTop: 20,
            borderTop: `1px solid ${colors.border}`,
          }}
        >
          {/* Previous button */}
          {canGoPrev ? (
            <button
              onClick={() => setActiveStep((prev) => Math.max(prev - 1, 0))}
              style={{
                fontFamily: font,
                fontSize: 13,
                background: "transparent",
                color: colors.textDim,
                border: `1px solid ${colors.border}`,
                borderRadius: 6,
                padding: "8px 20px",
                cursor: "pointer",
                fontWeight: 600,
                display: "flex",
                alignItems: "center",
                gap: 6,
              }}
            >
              ← Previous Stage
            </button>
          ) : (
            <div />
          )}

          {/* Status indicator */}
          <div style={{ fontFamily: font, fontSize: 11, color: colors.textMuted }}>
            {completedSteps.includes(activeStep)
              ? `✓ Stage ${String(activeStep + 1).padStart(2, "0")} completed`
              : `● Stage ${String(activeStep + 1).padStart(2, "0")} in progress`}
          </div>

          {/* Next button */}
          {canGoNext ? (
            <button
              onClick={goToNextStage}
              style={{
                fontFamily: font,
                fontSize: 13,
                background: `${colors.green}20`,
                color: colors.green,
                border: `1px solid ${colors.green}40`,
                borderRadius: 6,
                padding: "8px 20px",
                cursor: "pointer",
                fontWeight: 600,
                display: "flex",
                alignItems: "center",
                gap: 6,
              }}
            >
              Next Stage →
            </button>
          ) : (
            <div />
          )}
        </div>
      </div>
    </div>
  );
}

export default App;
