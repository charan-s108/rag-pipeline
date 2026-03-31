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

const RetrievalStage = ({
  query,
  setQuery,
  onSearch,
  retrievalLogs,
  retrievedChunks,
  isProcessing,
}) => {
  return (
    <div>
      <SectionTitle
        title="Query & Retrieval"
        subtitle="Search the vector store for relevant chunks."
      />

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
            onClick={() => {
              setQuery(s);
              onSearch(s);
            }}
            style={{
              fontFamily: font,
              fontSize: 11,
              background: `${colors.blue}15`,
              color: colors.textDim,
              border: `1px solid ${colors.border}`,
              borderRadius: 20,
              padding: "5px 12px",
              cursor: "pointer",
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
                Retrieved Chunks
              </div>
              <div style={{ maxHeight: 350, overflowY: "auto" }}>
                {retrievedChunks.map((c, i) => (
                  <div
                    key={c.id}
                    style={{
                      background: colors.bgCard,
                      border: `1px solid ${colors.border}`,
                      borderLeft: `3px solid ${colors.yellow}`,
                      borderRadius: 4,
                      padding: 12,
                      marginBottom: 8,
                    }}
                  >
                    <div style={{ fontFamily: font, fontSize: 13, color: colors.yellow, fontWeight: 700, marginBottom: 4 }}>
                      #{i + 1}
                    </div>
                    <div
                      style={{
                        fontFamily: font,
                        fontSize: 11,
                        color: colors.textDim,
                        lineHeight: 1.5,
                        maxHeight: 60,
                        overflow: "hidden",
                      }}
                    >
                      {c.text.slice(0, 180)}...
                    </div>
                    <div style={{ fontFamily: font, fontSize: 10, color: colors.textMuted, marginTop: 6 }}>
                      Source: {c.document} | {c.chunk}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

export default RetrievalStage;
