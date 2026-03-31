// ============================================================
// ChunkingStage.js — Stage 02: Text Chunking
// ============================================================

import React from "react";
import { font, colors } from "../../styles/theme";
import { SectionTitle } from "../ui";

const ChunkingStage = ({
  documents,
  chunkSize,
  setChunkSize,
  overlap,
  setOverlap,
  selectedDoc,
  setSelectedDoc,
  chunks,
  onRunChunking,
  isProcessing,
}) => {
  return (
    <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 20 }}>
      {/* Left — Controls + source document */}
      <div>
        <SectionTitle
          title="Text Chunking"
          subtitle="Split documents into semantic chunks with configurable overlap."
        />

        {/* Chunk controls */}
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
          <div style={{ display: "flex", alignItems: "center", gap: 8, flex: 1 }}>
            <span style={{ fontFamily: font, fontSize: 12, color: colors.textDim, whiteSpace: "nowrap" }}>
              Chunk Size
            </span>
            <input
              type="range"
              min={64}
              max={512}
              value={chunkSize}
              onChange={(e) => setChunkSize(Number(e.target.value))}
              style={{ flex: 1, accentColor: colors.blue }}
            />
            <span style={{ fontFamily: font, fontSize: 13, color: colors.text, fontWeight: 700, minWidth: 70 }}>
              {chunkSize} chars
            </span>
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: 8, flex: 1 }}>
            <span style={{ fontFamily: font, fontSize: 12, color: colors.textDim }}>Overlap</span>
            <input
              type="range"
              min={0}
              max={128}
              value={overlap}
              onChange={(e) => setOverlap(Number(e.target.value))}
              style={{ flex: 1, accentColor: colors.blue }}
            />
            <span style={{ fontFamily: font, fontSize: 13, color: colors.text, fontWeight: 700, minWidth: 70 }}>
              {overlap} chars
            </span>
          </div>
          <button
            onClick={onRunChunking}
            disabled={!selectedDoc || isProcessing}
            style={{
              fontFamily: font,
              fontSize: 13,
              background: colors.blue,
              color: "#fff",
              border: "none",
              borderRadius: 6,
              padding: "8px 20px",
              cursor: selectedDoc ? "pointer" : "not-allowed",
              opacity: selectedDoc ? 1 : 0.5,
              fontWeight: 700,
            }}
          >
            Run Chunking
          </button>
        </div>

        {/* Source document selector */}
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
          Source Document
        </div>
        <select
          value={selectedDoc}
          onChange={(e) => setSelectedDoc(e.target.value)}
          style={{
            width: "100%",
            fontFamily: font,
            fontSize: 13,
            background: colors.bgCard,
            color: colors.text,
            border: `1px solid ${colors.border}`,
            borderRadius: 6,
            padding: "10px 12px",
            marginBottom: 12,
            outline: "none",
          }}
        >
          <option value="">Select a document...</option>
          {Object.keys(documents).map((n) => (
            <option key={n} value={n}>
              {n}
            </option>
          ))}
        </select>

        {selectedDoc && documents[selectedDoc] && (
          <div
            style={{
              background: colors.termBg,
              border: `1px solid ${colors.border}`,
              borderRadius: 6,
              padding: 12,
              maxHeight: 250,
              overflowY: "auto",
              fontFamily: font,
              fontSize: 12,
              color: colors.cyan,
              lineHeight: 1.6,
              whiteSpace: "pre-wrap",
            }}
          >
            {documents[selectedDoc].content}
          </div>
        )}
      </div>

      {/* Right — Generated chunks */}
      <div>
        {chunks.length > 0 ? (
          <div>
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
              Generated Chunks ({chunks.length})
            </div>
            <div style={{ maxHeight: 450, overflowY: "auto" }}>
              {chunks.map((c) => (
                <div
                  key={c.id}
                  style={{
                    background: colors.bgCard,
                    border: `1px solid ${colors.border}`,
                    borderLeft: `3px solid ${colors.cyan}`,
                    borderRadius: 4,
                    padding: 12,
                    marginBottom: 8,
                  }}
                >
                  <div style={{ fontFamily: font, fontSize: 12, color: colors.yellow, fontWeight: 700, marginBottom: 6 }}>
                    {c.id}
                  </div>
                  <div
                    style={{
                      fontFamily: font,
                      fontSize: 11,
                      color: colors.textDim,
                      lineHeight: 1.5,
                      whiteSpace: "pre-wrap",
                      maxHeight: 80,
                      overflow: "hidden",
                    }}
                  >
                    {c.text.slice(0, 200)}...
                  </div>
                </div>
              ))}
            </div>
          </div>
        ) : (
          <div
            style={{
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              height: "100%",
              color: colors.textMuted,
              fontFamily: font,
              fontSize: 13,
            }}
          >
            Select a document to view
          </div>
        )}
      </div>
    </div>
  );
};

export default ChunkingStage;
