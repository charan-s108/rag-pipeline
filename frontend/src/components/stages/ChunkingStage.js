// ============================================================
// ChunkingStage.js — Stage 02: Text Chunking
// ============================================================

import React from "react";
import { font, colors } from "../../styles/theme";
import { SectionTitle } from "../ui";

const BASE_STRATEGIES = [
  {
    id: "fixed_boundary",
    label: "Fixed Size + Boundary Snap",
    desc: "Target N chars, snap to nearest sentence/paragraph end. Fast, consistent.",
  },
  {
    id: "recursive",
    label: "Recursive Splitting",
    desc: "Split on \\n\\n → \\n → .  → space in priority order. Good for mixed structure.",
  },
  {
    id: "sentence",
    label: "Sentence-Level",
    desc: "Group complete sentences up to chunk_size. Best for well-formed prose.",
  },
  {
    id: "structure_aware",
    label: "Structure-Aware",
    desc: "Split on markdown headers and numbered sections. Best for structured docs.",
  },
];

const SEMANTIC_STRATEGY = {
  id: "semantic",
  label: "Semantic (Embedding-Guided)",
  desc: "Embeds sentences and finds similarity drops to detect natural topic shifts. Most accurate — uses 1 Gemini batch call.",
  premium: true,
};

const SCORE_COLOR = (score) =>
  score >= 70 ? colors.green : score >= 45 ? colors.yellow : colors.textMuted;

const QualityBar = ({ score }) => (
  <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
    <div style={{ flex: 1, height: 4, background: colors.border, borderRadius: 2, overflow: "hidden" }}>
      <div style={{
        width: `${score}%`, height: "100%",
        background: SCORE_COLOR(score), borderRadius: 2, transition: "width 0.5s",
      }} />
    </div>
    <span style={{ fontFamily: font, fontSize: 10, color: SCORE_COLOR(score), fontWeight: 700, minWidth: 28 }}>
      {score}
    </span>
  </div>
);

// Find overlap between consecutive chunks via suffix/prefix matching
const getChunkOverlap = (chunkA, chunkB) => {
  if (!chunkA || !chunkB) return null;
  const steps = [200, 120, 80, 50, 30, 15];
  for (const len of steps) {
    if (chunkA.text.length < len || chunkB.text.length < len) continue;
    const suffix = chunkA.text.slice(-len).trim();
    if (suffix.length > 8 && chunkB.text.trimStart().startsWith(suffix)) {
      return { text: suffix, length: len };
    }
  }
  return null;
};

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
  strategy,
  setStrategy,
  recommendation,
  isRecommending,
  showQuality,
  showSemantic,
  latency,
}) => {
  const docSelected = Boolean(selectedDoc);
  const STRATEGIES = showSemantic
    ? [...BASE_STRATEGIES, SEMANTIC_STRATEGY]
    : BASE_STRATEGIES;

  return (
    <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 20 }}>
      {/* ── Left — Controls ─────────────────────────────────────── */}
      <div>
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 8 }}>
          <SectionTitle
            title="Text Chunking"
            subtitle="Split documents into semantic chunks with configurable overlap."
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

        {/* 1. Source Document */}
        <div style={{ marginBottom: 16 }}>
          <div style={{
            fontFamily: font, fontSize: 11, color: colors.textMuted,
            textTransform: "uppercase", letterSpacing: 2, marginBottom: 8,
          }}>
            Source Document
          </div>
          <select
            value={selectedDoc}
            onChange={(e) => setSelectedDoc(e.target.value)}
            style={{
              width: "100%", fontFamily: font, fontSize: 13,
              background: colors.bgCard, color: colors.text,
              border: `1px solid ${colors.border}`, borderRadius: 6,
              padding: "10px 12px", outline: "none", marginBottom: 10,
            }}
          >
            <option value="">Select a document...</option>
            {Object.keys(documents).map((n) => (
              <option key={n} value={n}>{n}</option>
            ))}
          </select>

          {selectedDoc && documents[selectedDoc] && (
            <div style={{
              background: colors.termBg, border: `1px solid ${colors.border}`,
              borderRadius: 6, padding: 12, maxHeight: 160, overflowY: "auto",
              fontFamily: font, fontSize: 12, color: colors.cyan,
              lineHeight: 1.6, whiteSpace: "pre-wrap",
            }}>
              {documents[selectedDoc].content}
            </div>
          )}
        </div>

        {/* 2. Chunking Strategy */}
        <div style={{
          background: colors.bgCard, border: `1px solid ${colors.border}`,
          borderRadius: 8, padding: 16, marginBottom: 12,
          opacity: docSelected ? 1 : 0.45,
          pointerEvents: docSelected ? "auto" : "none",
        }}>
          <div style={{
            display: "flex", alignItems: "center",
            justifyContent: "space-between", marginBottom: 10,
          }}>
            <span style={{
              fontFamily: font, fontSize: 11, color: colors.textMuted,
              textTransform: "uppercase", letterSpacing: 2,
            }}>
              Chunking Strategy
            </span>
            {isRecommending && (
              <span style={{ fontFamily: font, fontSize: 11, color: colors.purple }}>
                ✦ Analysing document…
              </span>
            )}
          </div>

          {!docSelected && (
            <div style={{
              fontFamily: font, fontSize: 12, color: colors.textMuted,
              textAlign: "center", padding: "12px 0",
            }}>
              Select a document above — strategy will be auto-recommended
            </div>
          )}

          {docSelected && recommendation && !isRecommending && (
            <div style={{
              background: `${colors.purple}10`, border: `1px solid ${colors.purple}40`,
              borderRadius: 6, padding: "10px 12px", marginBottom: 10,
            }}>
              <div style={{
                fontFamily: font, fontSize: 11, color: colors.purple,
                fontWeight: 700, marginBottom: 6,
              }}>
                ✦ Recommended: {STRATEGIES.find(s => s.id === recommendation.recommended)?.label || recommendation.recommended}
              </div>
              <div style={{
                fontFamily: font, fontSize: 11, color: colors.textDim,
                lineHeight: 1.5, marginBottom: 8,
              }}>
                {recommendation.reason}
              </div>
              <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                {BASE_STRATEGIES.map(s => {
                  const score = recommendation.scores[s.id] ?? 0;
                  return (
                    <div key={s.id} style={{ display: "flex", alignItems: "center", gap: 8 }}>
                      <span style={{
                        fontFamily: font, fontSize: 10,
                        color: s.id === recommendation.recommended ? colors.purple : colors.textMuted,
                        width: 180, whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis",
                        fontWeight: s.id === recommendation.recommended ? 700 : 400,
                      }}>
                        {s.label}
                      </span>
                      <div style={{ flex: 1, height: 5, background: colors.border, borderRadius: 3, overflow: "hidden" }}>
                        <div style={{
                          width: `${score}%`, height: "100%",
                          background: SCORE_COLOR(score), borderRadius: 3, transition: "width 0.5s",
                        }} />
                      </div>
                      <span style={{ fontFamily: font, fontSize: 10, color: SCORE_COLOR(score), width: 28, textAlign: "right" }}>
                        {score}
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {docSelected && (
            <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              {STRATEGIES.map((s) => {
                const isSelected = strategy === s.id;
                const isRecommended = recommendation?.recommended === s.id;
                return (
                  <div
                    key={s.id}
                    onClick={() => setStrategy(s.id)}
                    style={{
                      border: `1px solid ${isSelected ? colors.blue : s.premium ? colors.yellow + "50" : colors.border}`,
                      background: isSelected ? `${colors.blue}10` : s.premium ? `${colors.yellow}05` : "transparent",
                      borderRadius: 6, padding: "8px 12px", cursor: "pointer",
                      display: "flex", alignItems: "flex-start", gap: 10,
                    }}
                  >
                    <div style={{
                      width: 14, height: 14, borderRadius: "50%",
                      border: `2px solid ${isSelected ? colors.blue : colors.border}`,
                      background: isSelected ? colors.blue : "transparent",
                      marginTop: 2, flexShrink: 0,
                    }} />
                    <div style={{ flex: 1 }}>
                      <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                        <span style={{
                          fontFamily: font, fontSize: 12,
                          color: isSelected ? colors.blue : colors.text, fontWeight: 600,
                        }}>
                          {s.label}
                        </span>
                        {isRecommended && (
                          <span style={{
                            fontFamily: font, fontSize: 9, color: colors.purple,
                            background: `${colors.purple}20`, border: `1px solid ${colors.purple}40`,
                            borderRadius: 3, padding: "1px 5px", fontWeight: 700,
                          }}>
                            RECOMMENDED
                          </span>
                        )}
                        {s.premium && (
                          <span style={{
                            fontFamily: font, fontSize: 9, color: colors.yellow,
                            background: `${colors.yellow}15`, border: `1px solid ${colors.yellow}30`,
                            borderRadius: 3, padding: "1px 5px", fontWeight: 700,
                          }}>
                            PREMIUM · 1 API call
                          </span>
                        )}
                      </div>
                      <div style={{
                        fontFamily: font, fontSize: 10, color: colors.textMuted,
                        marginTop: 2, lineHeight: 1.4,
                      }}>
                        {s.desc}
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>

        {/* 3. Size + overlap sliders */}
        <div style={{
          background: colors.bgCard, border: `1px solid ${colors.border}`,
          borderRadius: 8, padding: 16, marginBottom: 12,
        }}>
          <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 12 }}>
            <span style={{ fontFamily: font, fontSize: 12, color: colors.textDim, whiteSpace: "nowrap" }}>
              Chunk Size
            </span>
            <input
              type="range" min={64} max={512} value={chunkSize}
              onChange={(e) => setChunkSize(Number(e.target.value))}
              style={{ flex: 1, accentColor: colors.blue }}
            />
            <span style={{ fontFamily: font, fontSize: 13, color: colors.text, fontWeight: 700, minWidth: 70 }}>
              {chunkSize} chars
            </span>
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <span style={{ fontFamily: font, fontSize: 12, color: colors.textDim }}>Overlap</span>
            <input
              type="range" min={0} max={128} value={overlap}
              onChange={(e) => setOverlap(Number(e.target.value))}
              style={{ flex: 1, accentColor: colors.blue }}
            />
            <span style={{ fontFamily: font, fontSize: 13, color: colors.text, fontWeight: 700, minWidth: 70 }}>
              {overlap} chars
            </span>
          </div>
        </div>

        {/* 4. Run button */}
        <button
          onClick={onRunChunking}
          disabled={!docSelected || isProcessing}
          style={{
            fontFamily: font, fontSize: 13, background: colors.blue, color: "#fff",
            border: "none", borderRadius: 6, padding: "10px 24px",
            cursor: docSelected ? "pointer" : "not-allowed",
            opacity: docSelected ? 1 : 0.5, fontWeight: 700, width: "100%",
          }}
        >
          {isProcessing ? "Chunking…" : "Run Chunking"}
        </button>
      </div>

      {/* ── Right — Generated chunks ─────────────────────────────── */}
      <div>
        {chunks.length > 0 ? (
          <div>
            <div style={{
              fontFamily: font, fontSize: 11, color: colors.textMuted,
              textTransform: "uppercase", letterSpacing: 2, marginBottom: 12,
              display: "flex", alignItems: "center", gap: 10,
            }}>
              Generated Chunks ({chunks.length})
              {showQuality && (
                <span style={{
                  fontFamily: font, fontSize: 9, color: colors.cyan,
                  background: `${colors.cyan}18`, border: `1px solid ${colors.cyan}40`,
                  borderRadius: 3, padding: "1px 6px", fontWeight: 700,
                }}>
                  QUALITY ON
                </span>
              )}
              {overlap > 0 && (
                <span style={{
                  fontFamily: font, fontSize: 9, color: colors.yellow,
                  background: `${colors.yellow}15`, border: `1px solid ${colors.yellow}30`,
                  borderRadius: 3, padding: "1px 6px",
                }}>
                  overlap viz
                </span>
              )}
            </div>
            <div style={{ maxHeight: 750, overflowY: "auto" }}>
              {chunks.map((c, i) => {
                const q = c.quality;
                const overlapInfo = overlap > 0 && i < chunks.length - 1
                  ? getChunkOverlap(c, chunks[i + 1])
                  : null;

                return (
                  <React.Fragment key={c.id}>
                    <div style={{
                      background: colors.bgCard,
                      border: `1px solid ${q && showQuality ? SCORE_COLOR(q.score) + "50" : colors.border}`,
                      borderLeft: `3px solid ${colors.cyan}`,
                      borderRadius: 4, padding: 12, marginBottom: overlapInfo ? 0 : 8,
                    }}>
                      <div style={{
                        fontFamily: font, fontSize: 12,
                        color: colors.yellow, fontWeight: 700, marginBottom: 6,
                        display: "flex", alignItems: "center", gap: 8,
                      }}>
                        {c.id}
                        {showQuality && q && (
                          <span style={{
                            fontFamily: font, fontSize: 10,
                            color: SCORE_COLOR(q.score),
                            background: `${SCORE_COLOR(q.score)}18`,
                            border: `1px solid ${SCORE_COLOR(q.score)}40`,
                            borderRadius: 3, padding: "1px 7px", fontWeight: 700,
                          }}>
                            Quality {q.score}/100
                          </span>
                        )}
                      </div>

                      {/* Quality score breakdown */}
                      {showQuality && q && (
                        <div style={{
                          background: `${colors.border}20`, borderRadius: 4, padding: "8px 10px",
                          marginBottom: 8, border: `1px solid ${colors.border}30`,
                        }}>
                          <div style={{ marginBottom: 4 }}>
                            <div style={{ fontFamily: font, fontSize: 9, color: colors.textMuted, marginBottom: 2 }}>Overall</div>
                            <QualityBar score={q.score} />
                          </div>
                          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 4, marginTop: 6 }}>
                            {[
                              { label: "Density", val: q.information_density != null ? Math.round(q.information_density * 100) : null },
                              { label: "Sentences", val: q.sentence_count != null ? Math.min(100, q.sentence_count * 20) : null },
                            ].filter(x => x.val != null).map(({ label, val }) => (
                              <div key={label}>
                                <div style={{ fontFamily: font, fontSize: 9, color: colors.textMuted, marginBottom: 2 }}>{label}</div>
                                <QualityBar score={Math.round(val)} />
                              </div>
                            ))}
                          </div>
                          <div style={{ display: "flex", gap: 6, marginTop: 6 }}>
                            {q.starts_clean != null && (
                              <span style={{
                                fontFamily: font, fontSize: 9,
                                color: q.starts_clean ? colors.green : colors.yellow,
                                background: q.starts_clean ? `${colors.green}18` : `${colors.yellow}18`,
                                border: `1px solid ${q.starts_clean ? colors.green : colors.yellow}40`,
                                borderRadius: 3, padding: "1px 5px",
                              }}>
                                {q.starts_clean ? "✓ clean start" : "⚠ rough start"}
                              </span>
                            )}
                            {q.ends_clean != null && (
                              <span style={{
                                fontFamily: font, fontSize: 9,
                                color: q.ends_clean ? colors.green : colors.yellow,
                                background: q.ends_clean ? `${colors.green}18` : `${colors.yellow}18`,
                                border: `1px solid ${q.ends_clean ? colors.green : colors.yellow}40`,
                                borderRadius: 3, padding: "1px 5px",
                              }}>
                                {q.ends_clean ? "✓ clean end" : "⚠ rough end"}
                              </span>
                            )}
                          </div>
                        </div>
                      )}

                      <div style={{
                        fontFamily: font, fontSize: 11, color: colors.textDim,
                        lineHeight: 1.6, whiteSpace: "pre-wrap",
                      }}>
                        {c.text}
                      </div>
                      <div style={{ fontFamily: font, fontSize: 10, color: colors.textMuted, marginTop: 4 }}>
                        {c.text.length} chars · chars {c.start_char}–{c.end_char}
                      </div>
                    </div>

                    {/* Overlap connector between chunks */}
                    {overlapInfo && (
                      <div style={{
                        display: "flex", alignItems: "flex-start", gap: 8,
                        padding: "6px 12px", marginBottom: 8,
                        background: `${colors.yellow}08`,
                        border: `1px dashed ${colors.yellow}35`,
                        borderTop: "none", borderRadius: "0 0 4px 4px",
                      }}>
                        <span style={{ fontFamily: font, fontSize: 10, color: colors.yellow, flexShrink: 0 }}>
                          ↔ {overlapInfo.length}ch overlap
                        </span>
                        <span style={{
                          fontFamily: font, fontSize: 10, color: `${colors.yellow}90`,
                          overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap",
                          flex: 1,
                        }}>
                          "{overlapInfo.text.slice(0, 100)}{overlapInfo.text.length > 100 ? "…" : ""}"
                        </span>
                      </div>
                    )}
                  </React.Fragment>
                );
              })}
            </div>
          </div>
        ) : (
          <div style={{
            display: "flex", alignItems: "center", justifyContent: "center",
            height: "100%", color: colors.textMuted, fontFamily: font, fontSize: 13,
          }}>
            Select a document and run chunking to view results
          </div>
        )}
      </div>
    </div>
  );
};

export default ChunkingStage;
