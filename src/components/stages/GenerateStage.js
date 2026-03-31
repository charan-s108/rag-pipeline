// ============================================================
// GenerateStage.js — Stage 06: Grounded Generation with Citations
// ============================================================

import React from "react";
import { font, colors } from "../../styles/theme";
import { SectionTitle, Badge } from "../ui";

const GenerateStage = ({
  retrievedChunks,
  generatedResponse,
  genMeta,
  isGenerating,
  onGenerate,
}) => {
  return (
    <div>
      <SectionTitle
        title="Grounded Generation"
        subtitle="Generate answers using retrieved context with citations."
      />

      {/* Model info + generate button */}
      <div style={{ display: "flex", gap: 12, marginBottom: 16, alignItems: "center", flexWrap: "wrap" }}>
        <span style={{ fontFamily: font, fontSize: 13, color: colors.textDim }}>Model:</span>
        <Badge text="Claude 3.5 Sonnet" color={colors.purple} />
        <span style={{ fontFamily: font, fontSize: 13, color: colors.textDim, marginLeft: 8 }}>
          Context Chunks:
        </span>
        <Badge text={String(retrievedChunks.length)} color={colors.blue} />
        {!isGenerating && !generatedResponse && (
          <button
            onClick={onGenerate}
            disabled={retrievedChunks.length === 0}
            style={{
              fontFamily: font,
              fontSize: 13,
              background: colors.green,
              color: "#000",
              border: "none",
              borderRadius: 6,
              padding: "8px 20px",
              cursor: "pointer",
              fontWeight: 700,
              marginLeft: "auto",
            }}
          >
            Generate Response
          </button>
        )}
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 20 }}>
        {/* Left — Retrieved context */}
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
            Retrieved Context
          </div>
          <div style={{ maxHeight: 350, overflowY: "auto" }}>
            {retrievedChunks.map((c, i) => (
              <div
                key={c.id}
                style={{
                  background: `${colors.blue}10`,
                  border: `1px solid ${colors.blue}30`,
                  borderRadius: 4,
                  padding: 12,
                  marginBottom: 8,
                }}
              >
                <span style={{ fontFamily: font, fontSize: 12, color: colors.blue, fontWeight: 700 }}>
                  [{i + 1}]{" "}
                </span>
                <span style={{ fontFamily: font, fontSize: 11, color: colors.textDim }}>
                  {c.document}
                </span>
                <div
                  style={{
                    fontFamily: font,
                    fontSize: 11,
                    color: colors.text,
                    lineHeight: 1.5,
                    marginTop: 6,
                    maxHeight: 60,
                    overflow: "hidden",
                  }}
                >
                  {c.text.slice(0, 200)}...
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Right — Generated response */}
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
            Generated Response
          </div>
          <div
            style={{
              background: colors.bgCard,
              border: `1px solid ${colors.border}`,
              borderRadius: 8,
              padding: 16,
              minHeight: 150,
            }}
          >
            {generatedResponse ? (
              <div style={{ fontFamily: font, fontSize: 13, color: colors.text, lineHeight: 1.8 }}>
                {generatedResponse.split(/(\[\d+\])/).map((part, i) => {
                  if (/^\[\d+\]$/.test(part)) {
                    return (
                      <span
                        key={i}
                        style={{
                          background: `${colors.blue}30`,
                          color: colors.blue,
                          padding: "1px 6px",
                          borderRadius: 3,
                          fontSize: 11,
                          fontWeight: 700,
                        }}
                      >
                        {part}
                      </span>
                    );
                  }
                  return <span key={i}>{part}</span>;
                })}
                {isGenerating && (
                  <span
                    style={{
                      display: "inline-block",
                      width: 8,
                      height: 16,
                      background: colors.green,
                      marginLeft: 2,
                      animation: "blink 1s infinite",
                    }}
                  />
                )}
              </div>
            ) : (
              <div style={{ color: colors.textMuted, fontFamily: font, fontSize: 13 }}>
                {isGenerating ? "Generating..." : "Click Generate Response to begin"}
              </div>
            )}
          </div>

          {/* Confidence / tokens / citations bar */}
          {genMeta && (
            <div style={{ display: "flex", gap: 16, marginTop: 12, alignItems: "center", flexWrap: "wrap" }}>
              <div style={{ flex: 1, minWidth: 150 }}>
                <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                  <span style={{ fontFamily: font, fontSize: 11, color: colors.textDim }}>Confidence:</span>
                  <div
                    style={{
                      flex: 1,
                      height: 8,
                      background: colors.border,
                      borderRadius: 4,
                      overflow: "hidden",
                    }}
                  >
                    <div
                      style={{
                        width: `${genMeta.confidence}%`,
                        height: "100%",
                        background: genMeta.confidence > 70 ? colors.green : colors.yellow,
                        borderRadius: 4,
                        transition: "width 1s",
                      }}
                    />
                  </div>
                  <span style={{ fontFamily: font, fontSize: 12, color: colors.green, fontWeight: 700 }}>
                    {genMeta.confidence}%
                  </span>
                </div>
              </div>
              <span style={{ fontFamily: font, fontSize: 12, color: colors.textDim }}>
                Tokens:{" "}
                <span style={{ color: colors.text }}>
                  {genMeta.tokensIn} in / {genMeta.tokensOut} out
                </span>
              </span>
              <span style={{ fontFamily: font, fontSize: 12, color: colors.textDim }}>
                Citations: <span style={{ color: colors.blue }}>{genMeta.citations}</span>
              </span>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

export default GenerateStage;
