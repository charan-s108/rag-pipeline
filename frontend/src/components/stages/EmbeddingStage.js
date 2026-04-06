// ============================================================
// EmbeddingStage.js — Stage 03: Embedding Generation
// ============================================================

import React, { useMemo } from "react";
import { font, colors } from "../../styles/theme";
import { SectionTitle, Badge } from "../ui";
import TerminalWindow from "../TerminalWindow";
import LogLine from "../LogLine";

// ── Cosine similarity helpers ──────────────────────────────────────────────────

function cosineSim(a, b) {
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  return denom === 0 ? 0 : dot / denom;
}

function simToColor(sim) {
  const t = Math.max(0, Math.min(1, sim));
  const r = Math.round((1 - t) * 40);
  const g = Math.round(60 + t * 150);
  const b = Math.round((1 - t) * 120 + 20);
  return `rgb(${r},${g},${b})`;
}

// ── Component ──────────────────────────────────────────────────────────────────

const EmbeddingStage = ({ chunks, embeddings, embedLogs, onGenerateEmbeddings, isProcessing, latency }) => {
  const heatmapData = useMemo(() => {
    if (!embeddings || embeddings.length < 2) return null;
    const vecs = embeddings.slice(0, 12).map(e => e.embedding);
    return {
      matrix: vecs.map(a => vecs.map(b => cosineSim(a, b))),
      labels: embeddings.slice(0, 12).map(e => e.chunkId),
    };
  }, [embeddings]);

  return (
    <div>
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 8 }}>
        <SectionTitle
          title="Embedding Generation"
          subtitle="Convert text chunks into 3072-dimensional vector embeddings via Google Gemini."
        />
        {latency != null && (
          <div style={{
            fontFamily: font, fontSize: 11, color: colors.textMuted,
            background: colors.bgCard, border: `1px solid ${colors.border}`,
            borderRadius: 4, padding: "3px 10px", marginBottom: 16,
          }}>
            ⏱ {latency}ms
          </div>
        )}
      </div>

      {/* Model info + generate button */}
      <div style={{
        background: colors.bgCard, border: `1px solid ${colors.border}`,
        borderRadius: 8, padding: 16, marginBottom: 16,
        display: "flex", alignItems: "center", gap: 16, flexWrap: "wrap",
      }}>
        <span style={{ fontFamily: font, fontSize: 13, color: colors.textDim }}>Model:</span>
        <Badge text="gemini-embedding-001" color={colors.purple} />
        <span style={{ fontFamily: font, fontSize: 13, color: colors.textDim }}>Dimensions:</span>
        <Badge text="3072" color={colors.blue} />
        <button
          onClick={onGenerateEmbeddings}
          disabled={chunks.length === 0 || isProcessing}
          style={{
            fontFamily: font, fontSize: 13, background: colors.blue, color: "#fff",
            border: "none", borderRadius: 6, padding: "8px 24px",
            cursor: chunks.length > 0 ? "pointer" : "not-allowed",
            opacity: chunks.length > 0 ? 1 : 0.5, fontWeight: 700, marginLeft: "auto",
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

        {/* Cosine Similarity Heatmap */}
        <div>
          <div style={{
            fontFamily: font, fontSize: 11, color: colors.textMuted,
            textTransform: "uppercase", letterSpacing: 2, marginBottom: 8,
            display: "flex", alignItems: "center", gap: 8,
          }}>
            Cosine Similarity Heatmap
            {heatmapData && (
              <span style={{
                fontFamily: font, fontSize: 9, color: colors.purple,
                background: `${colors.purple}18`, border: `1px solid ${colors.purple}40`,
                borderRadius: 3, padding: "1px 5px",
              }}>
                {heatmapData.labels.length}×{heatmapData.labels.length}
              </span>
            )}
          </div>

          {heatmapData ? (
            <div style={{
              background: colors.bgCard, border: `1px solid ${colors.border}`,
              borderRadius: 8, padding: 10,
              overflowX: "auto",
              display: "flex", flexDirection: "column", alignItems: "center",
            }}>
              {/* Matrix block — centered as a unit */}
              <div style={{ display: "inline-block" }}>
                {/* Column headers */}
                <div style={{ display: "flex", marginLeft: 44, marginBottom: 2 }}>
                  {heatmapData.labels.map((_, j) => (
                    <div key={j} style={{
                      width: 38, flexShrink: 0, textAlign: "center",
                      fontFamily: font, fontSize: 8, color: colors.textMuted,
                    }}>
                      C{j}
                    </div>
                  ))}
                </div>

                {/* Rows */}
                {heatmapData.matrix.map((row, i) => (
                  <div key={i} style={{ display: "flex", alignItems: "center", marginBottom: 2 }}>
                    <div style={{
                      width: 44, flexShrink: 0, fontFamily: font, fontSize: 8,
                      color: colors.textMuted, textAlign: "right", paddingRight: 6,
                    }}>
                      C{i}
                    </div>
                    {row.map((sim, j) => (
                      <div
                        key={j}
                        title={`${heatmapData.labels[i]} × ${heatmapData.labels[j]}: ${sim.toFixed(3)}`}
                        style={{
                          width: 36, height: 30, flexShrink: 0, marginRight: 2,
                          borderRadius: 3, background: simToColor(sim),
                          display: "flex", alignItems: "center", justifyContent: "center",
                          cursor: "default",
                        }}
                      >
                        <span style={{
                          fontFamily: font, fontSize: 8,
                          color: "rgba(255,255,255,0.9)",
                          fontWeight: i === j ? 900 : 400,
                        }}>
                          {sim.toFixed(2)}
                        </span>
                      </div>
                    ))}
                  </div>
                ))}

                {/* Legend — aligned to matrix width */}
                <div style={{ display: "flex", alignItems: "center", gap: 5, marginTop: 7, marginLeft: 44 }}>
                  <span style={{ fontFamily: font, fontSize: 9, color: colors.textMuted }}>Low</span>
                  <div style={{
                    width: heatmapData.labels.length * 38 - 2,
                    height: 5, borderRadius: 3, flexShrink: 0,
                    background: "linear-gradient(to right, rgb(0,60,120), rgb(0,150,80), rgb(0,210,50))",
                  }} />
                  <span style={{ fontFamily: font, fontSize: 9, color: colors.textMuted }}>High</span>
                </div>
              </div>
              <div style={{ fontFamily: font, fontSize: 9, color: colors.textMuted, marginTop: 6, textAlign: "center" }}>
                Hover cells for exact score · C0…Cn = chunk index
              </div>
            </div>
          ) : (
            <div style={{
              display: "flex", alignItems: "center", justifyContent: "center",
              background: colors.bgCard, border: `1px solid ${colors.border}`,
              borderRadius: 8, height: 200,
              fontFamily: font, fontSize: 12, color: colors.textMuted,
            }}>
              Heatmap appears after embeddings are generated
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

export default EmbeddingStage;
