// ============================================================
// DashboardStage.js — Stage 07: Pipeline Dashboard
// ============================================================

import React from "react";
import { font, colors } from "../../styles/theme";
import { SectionTitle, StatBox } from "../ui";

const DashboardStage = ({ dashData, genMeta, chunkSize, overlap, onLoadDashboard }) => {
  if (!dashData) {
    return (
      <div style={{ textAlign: "center", padding: 60 }}>
        <div style={{ fontFamily: font, fontSize: 16, color: colors.textDim }}>
          Complete all pipeline stages to view the dashboard
        </div>
        <button
          onClick={onLoadDashboard}
          style={{
            fontFamily: font,
            fontSize: 13,
            background: colors.green,
            color: "#000",
            border: "none",
            borderRadius: 6,
            padding: "10px 24px",
            cursor: "pointer",
            fontWeight: 700,
            marginTop: 16,
          }}
        >
          Load Dashboard
        </button>
      </div>
    );
  }

  return (
    <div>
      <SectionTitle
        title="Pipeline Dashboard"
        subtitle="Overview of your RAG pipeline metrics and performance."
      />

      {/* Stats row */}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 12, marginBottom: 20 }}>
        <StatBox label="Documents" value={dashData.totalDocs} color={colors.text} />
        <StatBox label="Chunks" value={dashData.totalChunks} color={colors.cyan} />
        <StatBox label="Vectors" value={dashData.totalVectors} color={colors.green} />
        <StatBox label="Dimensions" value={dashData.embeddingDims} color={colors.purple} />
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16 }}>
        {/* Pipeline configuration */}
        <div
          style={{
            background: colors.bgCard,
            border: `1px solid ${colors.border}`,
            borderRadius: 8,
            padding: 16,
          }}
        >
          <div
            style={{
              fontFamily: font,
              fontSize: 11,
              color: colors.textMuted,
              textTransform: "uppercase",
              letterSpacing: 2,
              marginBottom: 12,
            }}
          >
            Pipeline Configuration
          </div>
          {[
            ["Chunk Size", `${chunkSize} chars`],
            ["Overlap", `${overlap} chars`],
            ["Embedding Model", "all-MiniLM-L6-v2"],
            ["Index Algorithm", "HNSW"],
            ["Distance Metric", "Cosine"],
            ["LLM", "Claude 3.5 Sonnet"],
          ].map(([k, v]) => (
            <div
              key={k}
              style={{
                display: "flex",
                justifyContent: "space-between",
                padding: "6px 0",
                borderBottom: `1px solid ${colors.border}20`,
                fontFamily: font,
                fontSize: 12,
              }}
            >
              <span style={{ color: colors.textDim }}>{k}</span>
              <span style={{ color: colors.text }}>{v}</span>
            </div>
          ))}
        </div>

        {/* Performance metrics */}
        <div
          style={{
            background: colors.bgCard,
            border: `1px solid ${colors.border}`,
            borderRadius: 8,
            padding: 16,
          }}
        >
          <div
            style={{
              fontFamily: font,
              fontSize: 11,
              color: colors.textMuted,
              textTransform: "uppercase",
              letterSpacing: 2,
              marginBottom: 12,
            }}
          >
            Performance Metrics
          </div>
          {[
            ["Queries Executed", dashData.queriesRun],
            ["Avg Latency", dashData.avgLatency],
            ["Avg Chunk Size", `${dashData.avgChunkSize} chars`],
            ["Index Size", `${dashData.totalVectors} vectors`],
            ["Top-K Results", "5"],
            ["Confidence", genMeta ? `${genMeta.confidence}%` : "N/A"],
          ].map(([k, v]) => (
            <div
              key={k}
              style={{
                display: "flex",
                justifyContent: "space-between",
                padding: "6px 0",
                borderBottom: `1px solid ${colors.border}20`,
                fontFamily: font,
                fontSize: 12,
              }}
            >
              <span style={{ color: colors.textDim }}>{k}</span>
              <span style={{ color: colors.green }}>{v}</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};

export default DashboardStage;
