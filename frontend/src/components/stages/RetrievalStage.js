// ============================================================
// RetrievalStage.js — Stage 05: Query & Retrieval
// ============================================================

import React from "react";
import { font, colors } from "../../styles/theme";
import { SectionTitle } from "../ui";
import TerminalWindow from "../TerminalWindow";
import LogLine from "../LogLine";

const SUGGESTIONS = [
  "What is machine learning?",
  "Supervised vs unsupervised learning",
  "What is grounded generation?",
  "How does RAG retrieval work?",
  "Compare vector databases",
];

const METHOD_COLOR = {
  vector: colors.blue,
  bm25: colors.yellow,
  hybrid: colors.purple,
};

const RetrievalStage = ({
  query,
  setQuery,
  onSearch,
  retrievalLogs,
  retrievedChunks,
  isProcessing,
  transformResult,
  rerankResult,
  latency,
  config,
}) => {
  return (
    <div>
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 8 }}>
        <SectionTitle
          title="Query & Retrieval"
          subtitle="Search the vector store for relevant chunks."
        />
        {latency != null && (
          <div style={{
            fontFamily: font, fontSize: 11, color: colors.textMuted,
            background: colors.bgCard, border: `1px solid ${colors.border}`,
            borderRadius: 4, padding: "3px 10px",
          }}>
            ⏱ {latency}ms
          </div>
        )}
      </div>

      {/* HyDE query transform panel */}
      {config?.queryTransform && transformResult && (
        <div style={{
          background: `${colors.purple}0D`,
          border: `1px solid ${colors.purple}40`,
          borderRadius: 8,
          padding: 14,
          marginBottom: 12,
        }}>
          <div style={{
            fontFamily: font, fontSize: 10, color: colors.purple,
            textTransform: "uppercase", letterSpacing: 2, marginBottom: 10, fontWeight: 700,
          }}>
            ✦ HyDE — Query Transformation
          </div>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
            <div>
              <div style={{
                fontFamily: font, fontSize: 9, color: colors.textMuted,
                textTransform: "uppercase", letterSpacing: 1.5, marginBottom: 4,
              }}>
                Original Query
              </div>
              <div style={{
                fontFamily: font, fontSize: 12, color: colors.textDim,
                background: `${colors.border}30`, borderRadius: 4, padding: "8px 10px",
                border: `1px solid ${colors.border}`,
              }}>
                {transformResult.original}
              </div>
            </div>
            <div>
              <div style={{
                fontFamily: font, fontSize: 9, color: colors.purple,
                textTransform: "uppercase", letterSpacing: 1.5, marginBottom: 4,
              }}>
                Hypothetical Answer (used for embedding)
              </div>
              <div style={{
                fontFamily: font, fontSize: 12, color: colors.text,
                background: `${colors.purple}10`, borderRadius: 4, padding: "8px 10px",
                border: `1px solid ${colors.purple}30`,
                lineHeight: 1.5,
              }}>
                {transformResult.hypothetical}
              </div>
            </div>
          </div>
          {transformResult.latency_ms != null && (
            <div style={{ fontFamily: font, fontSize: 10, color: colors.textMuted, marginTop: 8 }}>
              Transform latency: {transformResult.latency_ms}ms
            </div>
          )}
        </div>
      )}

      {/* Query input */}
      <div
        style={{
          background: colors.bgCard,
          border: `1px solid ${colors.border}`,
          borderRadius: 8,
          padding: 4,
          marginBottom: 10,
        }}
      >
        <input
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && onSearch()}
          placeholder="Enter your query..."
          style={{
            width: "100%",
            fontFamily: font,
            fontSize: 14,
            background: "transparent",
            color: colors.text,
            border: "none",
            padding: "12px",
            outline: "none",
            boxSizing: "border-box",
          }}
        />
      </div>

      {/* Suggestion pills */}
      <div style={{ display: "flex", gap: 8, marginBottom: 16, flexWrap: "wrap", alignItems: "center" }}>
        <span style={{ fontFamily: font, fontSize: 11, color: colors.textMuted }}>TRY:</span>
        {SUGGESTIONS.map((s) => (
          <button
            key={s}
            onClick={() => { setQuery(s); onSearch(s); }}
            style={{
              fontFamily: font, fontSize: 11,
              background: `${colors.blue}15`, color: colors.textDim,
              border: `1px solid ${colors.border}`,
              borderRadius: 20, padding: "5px 12px", cursor: "pointer",
            }}
          >
            {s}
          </button>
        ))}
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 20 }}>
        {/* Terminal logs */}
        <TerminalWindow title="retrieval.log" maxH="350px">
          {retrievalLogs.map((l, i) => (
            <LogLine key={i} {...l} />
          ))}
        </TerminalWindow>

        {/* Retrieved chunks */}
        <div>
          {retrievedChunks.length > 0 && (
            <div>
              <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 8 }}>
                <div style={{
                  fontFamily: font, fontSize: 11, color: colors.textMuted,
                  textTransform: "uppercase", letterSpacing: 2,
                }}>
                  Retrieved Chunks
                </div>
                {rerankResult && (
                  <span style={{
                    fontFamily: font, fontSize: 9, fontWeight: 700,
                    color: colors.orange || colors.yellow,
                    background: `${colors.yellow}18`,
                    border: `1px solid ${colors.yellow}40`,
                    borderRadius: 3, padding: "1px 6px",
                  }}>
                    RERANKED · {rerankResult.method === "llm" ? "LLM" : "vector score"}
                  </span>
                )}
                {config?.deduplicate && (
                  <span style={{
                    fontFamily: font, fontSize: 9, fontWeight: 700, color: colors.cyan,
                    background: `${colors.cyan}18`,
                    border: `1px solid ${colors.cyan}40`,
                    borderRadius: 3, padding: "1px 6px",
                  }}>
                    DEDUPED
                  </span>
                )}
              </div>
              <div style={{ maxHeight: 350, overflowY: "auto" }}>
                {retrievedChunks.map((c, i) => {
                  const methodColor = METHOD_COLOR[c.retrieval_method] || colors.textDim;
                  return (
                    <div
                      key={c.id}
                      style={{
                        background: colors.bgCard,
                        border: `1px solid ${colors.border}`,
                        borderLeft: `3px solid ${colors.yellow}`,
                        borderRadius: 4, padding: 12, marginBottom: 8,
                      }}
                    >
                      {/* Rank + badges row */}
                      <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 6 }}>
                        <span style={{
                          fontFamily: font, fontSize: 13, color: colors.yellow, fontWeight: 700,
                        }}>
                          #{i + 1}
                        </span>
                        {c.retrieval_method && (
                          <span style={{
                            fontFamily: font, fontSize: 9, color: methodColor,
                            background: `${methodColor}18`,
                            border: `1px solid ${methodColor}40`,
                            borderRadius: 3, padding: "1px 5px",
                          }}>
                            {c.retrieval_method}
                          </span>
                        )}
                        {c.score != null && (
                          <span style={{
                            fontFamily: font, fontSize: 9, color: colors.textMuted,
                            marginLeft: "auto",
                          }}>
                            RRF {c.score.toFixed(4)} (retrieval)
                          </span>
                        )}
                        {c.vector_score != null && (
                          <span style={{
                            fontFamily: font, fontSize: 9,
                            color: c.vector_score >= 0.4 ? colors.green : colors.yellow,
                          }}>
                            cos {c.vector_score.toFixed(3)}
                          </span>
                        )}
                        {c.rerank_position != null && (
                          <span style={{
                            fontFamily: font, fontSize: 9, fontWeight: 700,
                            color: colors.orange || colors.yellow,
                            background: `${colors.yellow}18`,
                            border: `1px solid ${colors.yellow}40`,
                            borderRadius: 3, padding: "1px 5px",
                          }}>
                            rerank #{c.rerank_position}
                          </span>
                        )}
                      </div>
                      <div style={{
                        fontFamily: font, fontSize: 11, color: colors.textDim,
                        lineHeight: 1.5, whiteSpace: "pre-wrap",
                      }}>
                        {c.text}
                      </div>
                      <div style={{ fontFamily: font, fontSize: 10, color: colors.textMuted, marginTop: 6 }}>
                        {c.document} · {c.chunk}
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

export default RetrievalStage;
