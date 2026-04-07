// ============================================================
// HeroPage.js — Premium landing page for RAG Pipeline
// ============================================================

import React, { useEffect, useState } from "react";
import { font, colors } from "../styles/theme";

const PIPELINE_NODES = [
  { id: "01", label: "Ingestion",  icon: "⬆", desc: "PDF · TXT · CSV" },
  { id: "02", label: "Chunking",  icon: "⊞", desc: "5 strategies" },
  { id: "03", label: "Embedding", icon: "⬡", desc: "3072 dims" },
  { id: "04", label: "Storage",   icon: "◈", desc: "Qdrant HNSW" },
  { id: "05", label: "Retrieval", icon: "⌖", desc: "Hybrid search" },
  { id: "06", label: "Generate",  icon: "✦", desc: "Grounded + cited" },
  { id: "07", label: "Dashboard", icon: "▤", desc: "Metrics + export" },
];

const FEATURE_PILLS = [
  "HyDE Query Transformation",
  "LLM + Vector Reranking",
  "Chunk Deduplication",
  "SSE Streaming Generation",
  "LLM Evaluation (Gemini Judge)",
  "Embedding Similarity Heatmap",
  "Chunk Quality Scoring",
  "PDF Report Export",
];

const TECH_BADGES = [
  { label: "LangChain",        sub: "LLM components" },
  { label: "LangGraph",        sub: "pipeline orchestration" },
  { label: "FastAPI",          sub: "backend API" },
  { label: "Qdrant",           sub: "vector storage" },
  { label: "Gemini Judge",     sub: "LLM-as-a-Judge evaluation" },
  { label: "Gemini 2.5 Flash", sub: "embeddings + generation" },
];

export default function HeroPage({ onStart }) {
  const [cursor, setCursor] = useState(true);
  const [visible, setVisible] = useState(false);

  useEffect(() => {
    const t = setInterval(() => setCursor(v => !v), 530);
    const r = requestAnimationFrame(() => setVisible(true));
    return () => { clearInterval(t); cancelAnimationFrame(r); };
  }, []);

  return (
    <div style={{
      height: "100vh",
      background: colors.bg,
      color: colors.text,
      fontFamily: font,
      display: "flex",
      flexDirection: "column",
      position: "relative",
      overflow: "hidden",
    }}>
      {/* ── Decorative background grid ─────────────────────────── */}
      <div style={{
        position: "absolute", inset: 0, pointerEvents: "none",
        backgroundImage: `
          linear-gradient(${colors.border}18 1px, transparent 1px),
          linear-gradient(90deg, ${colors.border}18 1px, transparent 1px)
        `,
        backgroundSize: "48px 48px",
        maskImage: "radial-gradient(ellipse 80% 60% at 50% 0%, black 40%, transparent 100%)",
        WebkitMaskImage: "radial-gradient(ellipse 80% 60% at 50% 0%, black 40%, transparent 100%)",
      }} />

      {/* ── Glow orbs ──────────────────────────────────────────── */}
      <div style={{
        position: "absolute", top: -120, left: "20%",
        width: 500, height: 500, borderRadius: "50%",
        background: `radial-gradient(circle, ${colors.green}08 0%, transparent 70%)`,
        pointerEvents: "none",
      }} />
      <div style={{
        position: "absolute", top: 60, right: "10%",
        width: 300, height: 300, borderRadius: "50%",
        background: `radial-gradient(circle, ${colors.blue}08 0%, transparent 70%)`,
        pointerEvents: "none",
      }} />

      {/* ── Minimal nav bar ────────────────────────────────────── */}
      <div style={{
        padding: "12px 32px", display: "flex",
        alignItems: "center", justifyContent: "space-between",
        borderBottom: `1px solid ${colors.border}40`,
        position: "relative", zIndex: 10, flexShrink: 0,
      }}>
        <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
          <span style={{ color: colors.green, fontSize: 18, fontWeight: 800 }}>&gt;_</span>
          <span style={{ fontSize: 15, fontWeight: 800, letterSpacing: 1 }}>RAG Pipeline</span>
          <span style={{
            background: colors.border, padding: "2px 8px",
            borderRadius: 4, fontSize: 10, color: colors.textMuted,
          }}>
            v2.1.0
          </span>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
          <div style={{
            width: 7, height: 7, borderRadius: "50%", background: colors.green,
            boxShadow: `0 0 8px ${colors.green}`,
          }} />
          <span style={{ fontSize: 11, color: colors.green }}>All Systems Ready</span>
        </div>
      </div>

      {/* ── Hero content ───────────────────────────────────────── */}
      <div style={{
        flex: 1, display: "flex", flexDirection: "column",
        alignItems: "center", justifyContent: "center",
        padding: "12px 24px 0",
        position: "relative", zIndex: 10,
        opacity: visible ? 1 : 0,
        transform: visible ? "translateY(0)" : "translateY(16px)",
        transition: "opacity 0.6s ease, transform 0.6s ease",
        minHeight: 0,
      }}>
        {/* Top badge */}
        <div style={{
          fontFamily: font, fontSize: 10, fontWeight: 700,
          color: colors.green, letterSpacing: 3, textTransform: "uppercase",
          background: `${colors.green}12`, border: `1px solid ${colors.green}30`,
          borderRadius: 20, padding: "4px 16px", marginBottom: 18,
        }}>
          Interactive RAG Exploration
        </div>

        {/* Main headline */}
        <h1 style={{
          fontSize: "clamp(34px, 5.5vw, 62px)",
          fontWeight: 900, margin: 0, textAlign: "center",
          lineHeight: 1.1, letterSpacing: -1,
        }}>
          <span style={{ color: colors.green }}>&gt;_</span>{" "}
          <span style={{ color: colors.text }}>RAG</span>{" "}
          <span style={{ color: colors.textDim }}>Pipeline</span>
          <span style={{
            display: "inline-block", width: 4, height: "0.85em",
            background: colors.green, marginLeft: 4, verticalAlign: "middle",
            opacity: cursor ? 1 : 0, transition: "opacity 0.1s",
          }} />
        </h1>

        {/* Sub headline */}
        <p style={{
          fontSize: "clamp(13px, 1.6vw, 17px)",
          color: colors.textDim, textAlign: "center",
          margin: "12px 0 0", maxWidth: 540, lineHeight: 1.55,
        }}>
          Explore every step of Retrieval-Augmented Generation — from document ingestion
          to grounded generation — fully visualized and configurable.
        </p>

        {/* Pipeline node diagram */}
        <div style={{
          display: "flex", alignItems: "center",
          gap: 0, margin: "22px 0 18px", maxWidth: "100%",
        }}>
          {PIPELINE_NODES.map((node, i) => (
            <React.Fragment key={node.id}>
              <div style={{
                display: "flex", flexDirection: "column",
                alignItems: "center", gap: 5, flexShrink: 0,
              }}>
                <div style={{
                  width: 50, height: 50,
                  background: colors.bgCard, border: `1px solid ${colors.border}`,
                  borderRadius: 10, display: "flex", alignItems: "center", justifyContent: "center",
                  fontSize: 19, boxShadow: `0 0 16px ${colors.green}10`, position: "relative",
                }}>
                  {node.icon}
                  <span style={{
                    position: "absolute", top: -8, right: -8,
                    fontFamily: font, fontSize: 8, fontWeight: 700,
                    color: colors.green, background: colors.bg,
                    border: `1px solid ${colors.green}40`,
                    borderRadius: 3, padding: "1px 4px",
                  }}>
                    {node.id}
                  </span>
                </div>
                <div style={{ fontFamily: font, fontSize: 10, fontWeight: 700, color: colors.text, textAlign: "center" }}>
                  {node.label}
                </div>
                <div style={{ fontFamily: font, fontSize: 9, color: colors.textMuted, textAlign: "center" }}>
                  {node.desc}
                </div>
              </div>
              {i < PIPELINE_NODES.length - 1 && (
                <div style={{
                  width: 24, flexShrink: 0, height: 1,
                  background: `linear-gradient(to right, ${colors.green}60, ${colors.green}20)`,
                  position: "relative", top: -16,
                }}>
                  <div style={{
                    position: "absolute", right: -3, top: -3,
                    width: 6, height: 6, borderRadius: "50%",
                    background: colors.green, opacity: 0.4,
                  }} />
                </div>
              )}
            </React.Fragment>
          ))}
        </div>

        {/* CTA button */}
        <button
          onClick={onStart}
          style={{
            fontFamily: font, fontSize: 15, fontWeight: 800,
            background: colors.green, color: "#000",
            border: "none", borderRadius: 8,
            padding: "13px 38px", cursor: "pointer", letterSpacing: 0.5,
            boxShadow: `0 0 32px ${colors.green}40, 0 4px 20px rgba(0,0,0,0.4)`,
            transition: "transform 0.15s, box-shadow 0.15s",
          }}
          onMouseEnter={e => {
            e.currentTarget.style.transform = "translateY(-2px)";
            e.currentTarget.style.boxShadow = `0 0 48px ${colors.green}60, 0 8px 24px rgba(0,0,0,0.5)`;
          }}
          onMouseLeave={e => {
            e.currentTarget.style.transform = "translateY(0)";
            e.currentTarget.style.boxShadow = `0 0 32px ${colors.green}40, 0 4px 20px rgba(0,0,0,0.4)`;
          }}
        >
          Start Pipeline →
        </button>

        <p style={{ fontFamily: font, fontSize: 11, color: colors.textMuted, marginTop: 9 }}>
          Upload your documents · Query · Evaluate · Export
        </p>

        {/* Feature pills */}
        <div style={{
          display: "flex", flexWrap: "wrap", gap: 7,
          justifyContent: "center", maxWidth: 720,
          margin: "14px 0 16px",
        }}>
          {FEATURE_PILLS.map((f) => (
            <span key={f} style={{
              fontFamily: font, fontSize: 10, fontWeight: 600,
              color: colors.textDim, background: colors.bgCard,
              border: `1px solid ${colors.border}`,
              borderRadius: 20, padding: "5px 12px",
            }}>
              {f}
            </span>
          ))}
        </div>

        {/* Tech stack badges */}
        <div style={{ display: "flex", gap: 10, flexWrap: "wrap", justifyContent: "center" }}>
          {TECH_BADGES.map((t) => (
            <div key={t.label} style={{
              background: colors.bgCard, border: `1px solid ${colors.border}`,
              borderRadius: 6, padding: "8px 16px", textAlign: "center",
            }}>
              <div style={{ fontFamily: font, fontSize: 12, color: colors.text, fontWeight: 700 }}>{t.label}</div>
              <div style={{ fontFamily: font, fontSize: 9, color: colors.textMuted, marginTop: 2 }}>{t.sub}</div>
            </div>
          ))}
        </div>
      </div>

      {/* ── Footer ─────────────────────────────────────────────── */}
      <div style={{
        padding: "10px 32px",
        borderTop: `1px solid ${colors.border}30`,
        display: "grid",
        gridTemplateColumns: "1fr auto 1fr",
        alignItems: "center",
        position: "relative", zIndex: 10, flexShrink: 0,
      }}>
        <span style={{ fontFamily: font, fontSize: 10, color: colors.textMuted }}>
          7 pipeline stages · LangChain · LangGraph · Gemini LLM Judge
        </span>
        <span style={{
          fontFamily: font, fontSize: 10, color: colors.textMuted, textAlign: "center",
        }}>
          © {new Date().getFullYear()} Charan S · RAG Pipeline
        </span>
        <span style={{
          fontFamily: font, fontSize: 10, color: colors.textMuted, textAlign: "right",
        }}>
          Free-tier compatible · Google Gemini API
        </span>
      </div>
    </div>
  );
}
