// ============================================================
// DashboardStage.js — Stage 07: Pipeline Dashboard + PDF Export
// ============================================================

import React from "react";
import { font, colors } from "../../styles/theme";
import { SectionTitle, StatBox } from "../ui";

const FEATURE_LABELS = {
  queryTransform:   { label: "Query Transformation (HyDE)", stage: "Retrieval", cost: "1 Gemini call" },
  deduplicate:      { label: "Chunk Deduplication",          stage: "Retrieval", cost: "free" },
  rerank:           { label: "Vector Reranking",             stage: "Retrieval", cost: "free" },
  rerankLLM:        { label: "LLM Reranking",                stage: "Retrieval", cost: "1 Gemini call" },
  streaming:        { label: "Streaming Generation",         stage: "Generate",  cost: "free" },
  chunkQuality:     { label: "Chunk Quality Scores",         stage: "Chunking",  cost: "free" },
  embeddingHeatmap: { label: "Embedding Similarity Heatmap", stage: "Embedding", cost: "free" },
  ragas:            { label: "RAGAS Evaluation",             stage: "Generate",  cost: "2 Gemini calls" },
};

const STAGE_COLOR = {
  Chunking:  colors.cyan,
  Embedding: colors.purple,
  Retrieval: colors.yellow,
  Generate:  colors.green,
};

const LATENCY_LABELS = {
  chunk:    { label: "Chunking",         color: colors.cyan },
  embed:    { label: "Embedding",        color: colors.purple },
  store:    { label: "Vector Storage",   color: colors.blue },
  retrieve: { label: "Retrieval",        color: colors.yellow },
  generate: { label: "Generation",       color: colors.green },
  evaluate: { label: "RAGAS Evaluation", color: colors.textDim },
};

// ── PDF Export ────────────────────────────────────────────────────────────────
function exportReport({ dashData, genMeta, statsData, latencies, config, chunkSize, overlap }) {
  const activeFeatures = config
    ? Object.entries(config).filter(([, v]) => v).map(([k]) => FEATURE_LABELS[k]?.label || k)
    : [];

  const latencyRows = Object.entries(latencies || {})
    .filter(([k]) => LATENCY_LABELS[k])
    .map(([k, v]) => `<tr><td>${LATENCY_LABELS[k].label}</td><td>${v}ms</td></tr>`)
    .join("");

  const configRows = [
    ["Chunk Size", `${chunkSize} chars`],
    ["Overlap", `${overlap} chars`],
    ["Embedding Model", statsData?.embedding_model || "gemini-embedding-001"],
    ["Index Algorithm", statsData?.index_algorithm || "HNSW"],
    ["Distance Metric", "Cosine"],
    ["LLM", statsData?.llm_model || "gemini-2.5-flash"],
  ].map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join("");

  const html = `<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8"/>
  <title>RAG Pipeline Report</title>
  <style>
    body { font-family: 'Courier New', monospace; background: #0d1117; color: #e6edf3; margin: 0; padding: 32px; }
    h1 { color: #3fb950; font-size: 22px; border-bottom: 1px solid #30363d; padding-bottom: 10px; }
    h2 { color: #8b949e; font-size: 13px; text-transform: uppercase; letter-spacing: 2px; margin-top: 28px; margin-bottom: 10px; }
    table { width: 100%; border-collapse: collapse; margin-bottom: 16px; }
    td { padding: 6px 10px; border-bottom: 1px solid #21262d; font-size: 13px; }
    td:first-child { color: #8b949e; width: 50%; }
    td:last-child { color: #e6edf3; }
    .stat-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 24px; }
    .stat { background: #161b22; border: 1px solid #30363d; border-radius: 6px; padding: 12px; text-align: center; }
    .stat-val { font-size: 24px; color: #3fb950; font-weight: 700; }
    .stat-label { font-size: 10px; color: #8b949e; margin-top: 4px; text-transform: uppercase; letter-spacing: 1px; }
    .feature-tag { display: inline-block; background: #3fb95020; border: 1px solid #3fb95040; border-radius: 3px; padding: 2px 8px; margin: 3px; font-size: 11px; color: #3fb950; }
    .footer { margin-top: 40px; padding-top: 16px; border-top: 1px solid #30363d; font-size: 11px; color: #484f58; }
    @media print { body { background: #0d1117 !important; -webkit-print-color-adjust: exact; print-color-adjust: exact; } }
  </style>
</head>
<body>
  <h1>&gt;_ RAG Pipeline · Session Report</h1>
  <p style="color:#8b949e;font-size:12px;margin-top:-8px;">Generated: ${new Date().toLocaleString()}</p>

  <h2>Pipeline Statistics</h2>
  <div class="stat-grid">
    <div class="stat"><div class="stat-val">${dashData?.totalDocs ?? "—"}</div><div class="stat-label">Documents</div></div>
    <div class="stat"><div class="stat-val">${dashData?.totalChunks ?? "—"}</div><div class="stat-label">Chunks</div></div>
    <div class="stat"><div class="stat-val">${dashData?.totalVectors ?? "—"}</div><div class="stat-label">Vectors</div></div>
    <div class="stat"><div class="stat-val">${dashData?.queriesRun ?? "—"}</div><div class="stat-label">Queries</div></div>
  </div>

  <h2>Pipeline Configuration</h2>
  <table>${configRows}</table>

  ${latencyRows ? `<h2>Latency Breakdown</h2>
  <table>${latencyRows}</table>` : ""}

  ${genMeta ? `<h2>Generation Metrics</h2>
  <table>
    <tr><td>Confidence</td><td>${genMeta.confidence}%</td></tr>
    <tr><td>Tokens In / Out</td><td>${genMeta.tokensIn} / ${genMeta.tokensOut}</td></tr>
    <tr><td>Citations Used</td><td>${genMeta.citations}</td></tr>
    <tr><td>Model</td><td>${genMeta.model}</td></tr>
  </table>` : ""}

  <h2>Optional Features Enabled</h2>
  ${activeFeatures.length > 0
    ? activeFeatures.map(f => `<span class="feature-tag">${f}</span>`).join("")
    : "<p style='color:#484f58;font-size:12px;'>No optional features were enabled this session.</p>"}

  <div class="footer">RAG Pipeline v2.0 · Powered by Google Gemini · Qdrant Vector DB</div>
</body>
</html>`;

  const win = window.open("", "_blank");
  win.document.write(html);
  win.document.close();
  setTimeout(() => win.print(), 400);
}

// ── Component ─────────────────────────────────────────────────────────────────

const DashboardStage = ({
  dashData,
  genMeta,
  chunkSize,
  overlap,
  onLoadDashboard,
  statsData,
  latencies,
  config,
}) => {
  const activeFeatures = config
    ? Object.entries(config).filter(([, v]) => v)
    : [];

  const latencyEntries = Object.entries(latencies || {}).filter(([k]) => LATENCY_LABELS[k]);
  const totalLatency = latencyEntries.reduce((s, [, v]) => s + (v || 0), 0);

  if (!dashData) {
    return (
      <div style={{ textAlign: "center", padding: 60 }}>
        <div style={{ fontFamily: font, fontSize: 16, color: colors.textDim }}>
          Complete all pipeline stages to view the dashboard
        </div>
        <button
          onClick={onLoadDashboard}
          style={{
            fontFamily: font, fontSize: 13, background: colors.green, color: "#000",
            border: "none", borderRadius: 6, padding: "10px 24px",
            cursor: "pointer", fontWeight: 700, marginTop: 16,
          }}
        >
          Load Dashboard
        </button>
      </div>
    );
  }

  return (
    <div>
      <div style={{ display: "flex", alignItems: "flex-start", justifyContent: "space-between", flexWrap: "wrap", gap: 12, marginBottom: 4 }}>
        <SectionTitle
          title="Pipeline Dashboard"
          subtitle="Full session report — metrics, configuration, and optional features."
        />
        <button
          onClick={() => exportReport({ dashData, genMeta, statsData, latencies, config, chunkSize, overlap })}
          style={{
            fontFamily: font, fontSize: 12, fontWeight: 700,
            background: `${colors.green}20`, color: colors.green,
            border: `1px solid ${colors.green}50`, borderRadius: 6,
            padding: "8px 18px", cursor: "pointer",
            display: "flex", alignItems: "center", gap: 8,
          }}
        >
          <span style={{ fontSize: 14 }}>↓</span> Export PDF Report
        </button>
      </div>

      {/* Stats row */}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 12, marginBottom: 20 }}>
        <StatBox label="Documents" value={dashData.totalDocs} color={colors.text} />
        <StatBox label="Chunks" value={dashData.totalChunks} color={colors.cyan} />
        <StatBox label="Vectors" value={dashData.totalVectors} color={colors.green} />
        <StatBox label="Dimensions" value={dashData.embeddingDims} color={colors.purple} />
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16, marginBottom: 16 }}>
        {/* Pipeline configuration */}
        <div style={{ background: colors.bgCard, border: `1px solid ${colors.border}`, borderRadius: 8, padding: 16 }}>
          <div style={{
            fontFamily: font, fontSize: 11, color: colors.textMuted,
            textTransform: "uppercase", letterSpacing: 2, marginBottom: 12,
          }}>
            Pipeline Configuration
          </div>
          {[
            ["Chunk Size", `${chunkSize} chars`],
            ["Overlap", `${overlap} chars`],
            ["Embedding Model", statsData?.embedding_model || "gemini-embedding-001"],
            ["Index Algorithm", statsData?.index_algorithm || "HNSW"],
            ["Distance Metric", "Cosine"],
            ["LLM", statsData?.llm_model || "gemini-2.5-flash"],
          ].map(([k, v]) => (
            <div key={k} style={{
              display: "flex", justifyContent: "space-between", padding: "6px 0",
              borderBottom: `1px solid ${colors.border}20`, fontFamily: font, fontSize: 12,
            }}>
              <span style={{ color: colors.textDim }}>{k}</span>
              <span style={{ color: colors.text }}>{v}</span>
            </div>
          ))}
        </div>

        {/* Performance metrics */}
        <div style={{ background: colors.bgCard, border: `1px solid ${colors.border}`, borderRadius: 8, padding: 16 }}>
          <div style={{
            fontFamily: font, fontSize: 11, color: colors.textMuted,
            textTransform: "uppercase", letterSpacing: 2, marginBottom: 12,
          }}>
            Performance Metrics
          </div>
          {[
            ["Queries Executed", dashData.queriesRun],
            ["Avg Chunk Size", `${dashData.avgChunkSize} chars`],
            ["Index Size", `${dashData.totalVectors} vectors`],
            ["Top-K Results", "5"],
            ["Confidence", genMeta ? `${genMeta.confidence}%` : "N/A"],
            ["Tokens In / Out", genMeta ? `${genMeta.tokensIn} / ${genMeta.tokensOut}` : "N/A"],
          ].map(([k, v]) => (
            <div key={k} style={{
              display: "flex", justifyContent: "space-between", padding: "6px 0",
              borderBottom: `1px solid ${colors.border}20`, fontFamily: font, fontSize: 12,
            }}>
              <span style={{ color: colors.textDim }}>{k}</span>
              <span style={{ color: colors.green }}>{v}</span>
            </div>
          ))}
        </div>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: activeFeatures.length > 0 ? "1fr 1fr" : "1fr", gap: 16 }}>
        {/* Latency Breakdown */}
        <div style={{ background: colors.bgCard, border: `1px solid ${colors.border}`, borderRadius: 8, padding: 16 }}>
          <div style={{
            fontFamily: font, fontSize: 11, color: colors.textMuted,
            textTransform: "uppercase", letterSpacing: 2, marginBottom: 12,
            display: "flex", justifyContent: "space-between", alignItems: "center",
          }}>
            <span>Latency Breakdown</span>
            {totalLatency > 0 && (
              <span style={{ color: colors.green, fontWeight: 700 }}>{totalLatency}ms total</span>
            )}
          </div>
          {latencyEntries.length > 0 ? latencyEntries.map(([k, v]) => {
            const { label, color } = LATENCY_LABELS[k];
            const pct = totalLatency > 0 ? Math.round((v / totalLatency) * 100) : 0;
            return (
              <div key={k} style={{ marginBottom: 10 }}>
                <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 4 }}>
                  <span style={{ fontFamily: font, fontSize: 11, color: colors.textDim }}>{label}</span>
                  <span style={{ fontFamily: font, fontSize: 11, color, fontWeight: 700 }}>{v}ms</span>
                </div>
                <div style={{ height: 5, background: colors.border, borderRadius: 3, overflow: "hidden" }}>
                  <div style={{
                    width: `${pct}%`, height: "100%",
                    background: color, borderRadius: 3, transition: "width 0.6s",
                  }} />
                </div>
              </div>
            );
          }) : (
            <div style={{ fontFamily: font, fontSize: 12, color: colors.textMuted }}>
              Run the full pipeline to see stage latencies.
            </div>
          )}
        </div>

        {/* Optional Features Active */}
        <div style={{ background: colors.bgCard, border: `1px solid ${colors.border}`, borderRadius: 8, padding: 16 }}>
          <div style={{
            fontFamily: font, fontSize: 11, color: colors.textMuted,
            textTransform: "uppercase", letterSpacing: 2, marginBottom: 12,
            display: "flex", justifyContent: "space-between", alignItems: "center",
          }}>
            <span>Optional Features</span>
            {activeFeatures.length > 0 && (
              <span style={{
                fontFamily: font, fontSize: 10, fontWeight: 700,
                background: colors.green, color: "#000",
                borderRadius: 8, padding: "1px 7px",
              }}>
                {activeFeatures.length} active
              </span>
            )}
          </div>

          {activeFeatures.length === 0 ? (
            <div style={{ fontFamily: font, fontSize: 12, color: colors.textMuted, lineHeight: 1.6 }}>
              No optional features were enabled this session.
              Use <span style={{ color: colors.green }}>⚙ Pipeline Options</span> to toggle features.
            </div>
          ) : (
            <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              {activeFeatures.map(([key]) => {
                const meta = FEATURE_LABELS[key];
                if (!meta) return null;
                const stageColor = STAGE_COLOR[meta.stage] || colors.textDim;
                return (
                  <div key={key} style={{
                    display: "flex", alignItems: "center", gap: 10,
                    padding: "6px 10px",
                    background: `${stageColor}08`,
                    border: `1px solid ${stageColor}30`,
                    borderRadius: 6,
                  }}>
                    <div style={{
                      width: 8, height: 8, borderRadius: "50%",
                      background: colors.green, flexShrink: 0,
                      boxShadow: `0 0 6px ${colors.green}`,
                    }} />
                    <div style={{ flex: 1 }}>
                      <span style={{ fontFamily: font, fontSize: 11, color: colors.text, fontWeight: 600 }}>
                        {meta.label}
                      </span>
                    </div>
                    <span style={{
                      fontFamily: font, fontSize: 9,
                      color: stageColor,
                      background: `${stageColor}18`,
                      border: `1px solid ${stageColor}40`,
                      borderRadius: 3, padding: "1px 5px",
                    }}>
                      {meta.stage}
                    </span>
                    <span style={{
                      fontFamily: font, fontSize: 9,
                      color: meta.cost === "free" ? colors.textMuted : colors.yellow,
                    }}>
                      {meta.cost}
                    </span>
                  </div>
                );
              })}
            </div>
          )}

          {activeFeatures.length > 0 && (
            <div style={{
              marginTop: 12, padding: "8px 10px",
              background: `${colors.green}08`, border: `1px solid ${colors.green}20`,
              borderRadius: 6, fontFamily: font, fontSize: 10, color: colors.textMuted,
              lineHeight: 1.5,
            }}>
              These features are captured in the PDF export for reproducibility.
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

export default DashboardStage;
