// ============================================================
// EmbeddingStage.js — Stage 03: Embedding Generation
// ============================================================

import React from "react";
import { font, colors } from "../../styles/theme";
import { SectionTitle, Badge } from "../ui";
import TerminalWindow from "../TerminalWindow";
import LogLine from "../LogLine";

const EmbeddingStage = ({ chunks, embeddings, embedLogs, onGenerateEmbeddings, isProcessing }) => {
  return (
    <div>
      <SectionTitle
        title="Embedding Generation"
        subtitle="Convert text chunks into 384-dimensional vector embeddings."
      />

      {/* Model info + generate button */}
      <div
        style={{
          background: colors.bgCard,
          border: `1px solid ${colors.border}`,
          borderRadius: 8,
          padding: 16,
          marginBottom: 16,
          display: "flex",
          alignItems: "center",
          gap: 16,
          flexWrap: "wrap",
        }}
      >
        <span style={{ fontFamily: font, fontSize: 13, color: colors.textDim }}>Model:</span>
        <Badge text="all-MiniLM-L6-v2" color={colors.purple} />
        <span style={{ fontFamily: font, fontSize: 13, color: colors.textDim }}>Dimensions:</span>
        <Badge text="384" color={colors.blue} />
        <button
          onClick={onGenerateEmbeddings}
          disabled={chunks.length === 0 || isProcessing}
          style={{
            fontFamily: font,
            fontSize: 13,
            background: colors.blue,
            color: "#fff",
            border: "none",
            borderRadius: 6,
            padding: "8px 24px",
            cursor: chunks.length > 0 ? "pointer" : "not-allowed",
            opacity: chunks.length > 0 ? 1 : 0.5,
            fontWeight: 700,
            marginLeft: "auto",
          }}
        >
          Generate Embeddings
        </button>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 20 }}>
        {/* Terminal logs */}
        <TerminalWindow title="embedding.log" maxH="350px">
          {embedLogs.map((l, i) => (
            <LogLine key={i} {...l} />
          ))}
        </TerminalWindow>

        {/* Embedding heatmap matrix */}
        <div>
          {embeddings.length > 0 && (
            <div>
              <div
                style={{
                  fontFamily: font,
                  fontSize: 11,
                  color: colors.textMuted,
                  textTransform: "uppercase",
                  letterSpacing: 2,
                  marginBottom: 8,
                }}
              >
                Embedding Matrix
              </div>
              <div
                style={{
                  display: "grid",
                  gridTemplateColumns: `repeat(24, 1fr)`,
                  gap: 2,
                  background: colors.bgCard,
                  border: `1px solid ${colors.border}`,
                  borderRadius: 8,
                  padding: 8,
                }}
              >
                {embeddings.slice(0, 8).flatMap((e, ei) =>
                  e.embedding.slice(0, 24).map((v, vi) => {
                    const r = v < 0 ? Math.min(255, Math.floor(Math.abs(v) * 255)) : 0;
                    const g = v > 0 ? Math.min(255, Math.floor(v * 255)) : 0;
                    return (
                      <div
                        key={`${ei}-${vi}`}
                        style={{
                          width: "100%",
                          aspectRatio: "1",
                          borderRadius: 2,
                          background: `rgb(${r}, ${g}, ${Math.floor(Math.abs(v) * 40)})`,
                          minWidth: 4,
                        }}
                      />
                    );
                  })
                )}
              </div>
              <div
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  marginTop: 8,
                  fontFamily: font,
                  fontSize: 10,
                  color: colors.textMuted,
                }}
              >
                <span style={{ color: colors.red }}>-1.0</span>
                <span>0.0</span>
                <span style={{ color: colors.green }}>+1.0</span>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

export default EmbeddingStage;
