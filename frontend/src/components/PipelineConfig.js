// ============================================================
// PipelineConfig.js — Optional feature toggles (global)
// ============================================================

import React, { useState } from "react";
import { font, colors } from "../styles/theme";

const FEATURES = [
  {
    key: "queryTransform",
    label: "Query Transformation",
    sub: "HyDE — embed a hypothetical answer instead of the raw query",
    stage: "Retrieval",
    cost: "1 Gemini call",
  },
  {
    key: "deduplicate",
    label: "Chunk Deduplication",
    sub: "Remove identical chunks before returning results",
    stage: "Retrieval",
    cost: "free",
  },
  {
    key: "rerank",
    label: "Reranking",
    sub: "Re-sort by raw vector score after RRF fusion",
    stage: "Retrieval",
    cost: "free",
  },
  {
    key: "rerankLLM",
    label: "LLM Reranking",
    sub: "Ask Gemini to judge relevance order (overrides vector rerank)",
    stage: "Retrieval",
    cost: "1 Gemini call",
  },
  {
    key: "streaming",
    label: "Streaming Generation",
    sub: "Stream tokens as they arrive instead of waiting for full response",
    stage: "Generate",
    cost: "free",
  },
  {
    key: "chunkQuality",
    label: "Chunk Quality Scores",
    sub: "Score each chunk for coherence, density, and clean boundaries",
    stage: "Chunking",
    cost: "free",
  },
  {
    key: "semanticChunking",
    label: "Semantic Chunking",
    sub: "Embedding-guided boundary detection — finds natural topic shifts",
    stage: "Chunking",
    cost: "1 Gemini batch call",
  },
  {
    key: "evaluate",
    label: "LLM Evaluation",
    sub: "Answer relevance · Context relevance · Groundedness — Gemini Judge",
    stage: "Generate",
    cost: "1 Gemini call",
  },
];

const Toggle = ({ on, onToggle }) => (
  <div
    onClick={onToggle}
    style={{
      width: 36,
      height: 20,
      borderRadius: 10,
      background: on ? colors.green : colors.border,
      position: "relative",
      cursor: "pointer",
      transition: "background 0.2s",
      flexShrink: 0,
    }}
  >
    <div
      style={{
        position: "absolute",
        top: 3,
        left: on ? 19 : 3,
        width: 14,
        height: 14,
        borderRadius: "50%",
        background: "#fff",
        transition: "left 0.2s",
      }}
    />
  </div>
);

const STAGE_COLOR = {
  Chunking:  colors.cyan,
  Embedding: colors.purple,
  Retrieval: colors.yellow,
  Generate:  colors.green,
};

const PipelineConfig = ({ config, setConfig }) => {
  const [open, setOpen] = useState(false);

  const toggle = (key) =>
    setConfig((prev) => ({ ...prev, [key]: !prev[key] }));

  const activeCount = Object.values(config).filter(Boolean).length;

  return (
    <div style={{ position: "relative" }}>
      {/* Trigger button */}
      <button
        onClick={() => setOpen((v) => !v)}
        style={{
          fontFamily: font,
          fontSize: 12,
          background: "transparent",
          border: `1px solid ${activeCount > 0 ? colors.green : colors.border}`,
          color: activeCount > 0 ? colors.green : colors.textDim,
          borderRadius: 6,
          padding: "5px 14px",
          cursor: "pointer",
          display: "flex",
          alignItems: "center",
          gap: 8,
        }}
      >
        <span style={{ fontSize: 14 }}>⚙</span>
        Pipeline Options
        {activeCount > 0 && (
          <span style={{
            background: colors.green,
            color: "#000",
            borderRadius: 10,
            fontSize: 10,
            padding: "1px 6px",
            fontWeight: 700,
          }}>
            {activeCount} on
          </span>
        )}
      </button>

      {/* Dropdown panel */}
      {open && (
        <div
          style={{
            position: "absolute",
            top: "calc(100% + 8px)",
            right: 0,
            width: 380,
            background: colors.bgCard,
            border: `1px solid ${colors.border}`,
            borderRadius: 8,
            padding: 16,
            zIndex: 100,
            boxShadow: "0 8px 32px rgba(0,0,0,0.4)",
          }}
        >
          <div style={{
            fontFamily: font, fontSize: 10, color: colors.textMuted,
            textTransform: "uppercase", letterSpacing: 2, marginBottom: 12,
          }}>
            Optional Features — all toggleable, all free unless noted
          </div>

          {FEATURES.map((f) => (
            <div
              key={f.key}
              style={{
                display: "flex",
                alignItems: "flex-start",
                gap: 12,
                padding: "8px 0",
                borderBottom: `1px solid ${colors.border}30`,
              }}
            >
              <Toggle on={!!config[f.key]} onToggle={() => toggle(f.key)} />
              <div style={{ flex: 1 }}>
                <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                  <span style={{ fontFamily: font, fontSize: 12, color: colors.text, fontWeight: 600 }}>
                    {f.label}
                  </span>
                  <span style={{
                    fontFamily: font, fontSize: 9,
                    color: STAGE_COLOR[f.stage] || colors.textMuted,
                    background: `${STAGE_COLOR[f.stage] || colors.border}18`,
                    border: `1px solid ${STAGE_COLOR[f.stage] || colors.border}40`,
                    borderRadius: 3, padding: "1px 5px",
                  }}>
                    {f.stage}
                  </span>
                  {f.cost !== "free" && (
                    <span style={{
                      fontFamily: font, fontSize: 9, color: colors.yellow,
                      background: `${colors.yellow}15`,
                      border: `1px solid ${colors.yellow}30`,
                      borderRadius: 3, padding: "1px 5px",
                    }}>
                      {f.cost}
                    </span>
                  )}
                </div>
                <div style={{ fontFamily: font, fontSize: 10, color: colors.textMuted, marginTop: 2, lineHeight: 1.4 }}>
                  {f.sub}
                </div>
              </div>
            </div>
          ))}

          <div style={{
            marginTop: 12, fontFamily: font, fontSize: 10,
            color: colors.textMuted, lineHeight: 1.5,
          }}>
            Gemini free tier: ~1500 req/day · Paid options cost a few extra tokens per query.
          </div>
        </div>
      )}
    </div>
  );
};

export default PipelineConfig;
