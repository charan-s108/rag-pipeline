// ============================================================
// GenerateStage.js — Stage 06: Grounded Generation with Citations
// ============================================================

import React, { useState, useMemo } from "react";
import { font, colors } from "../../styles/theme";
import { SectionTitle, Badge } from "../ui";

// ── Grounding helpers ──────────────────────────────────────────────────────────

const STOP = new Set([
  "this","that","with","from","they","their","which","have","been","into",
  "also","more","some","than","each","when","then","these","those","such",
  "both","about","through","would","could","should","where","there","here",
  "were","will","what","just","only","even","much","many","most","very",
  "rather","while","after","before","during","since","across","between",
  "using","used","uses","like","make","made","helps","help","allows","allow",
]);

function extractKeywords(text) {
  return [
    ...new Set(
      text
        .toLowerCase()
        .replace(/[^a-z\s]/g, " ")
        .split(/\s+/)
        .filter(w => w.length > 3 && !STOP.has(w))
    ),
  ];
}

function buildGroundingData(response, chunks) {
  const citationRegex = /\[(\d+)\]/g;
  const fragmentsMap = new Map();
  let match;

  while ((match = citationRegex.exec(response)) !== null) {
    const citeNum = parseInt(match[1]);
    const pos = match.index;
    const before = response.slice(0, pos);

    const lastPunct = Math.max(
      before.lastIndexOf(". ") + 2,
      before.lastIndexOf("! ") + 2,
      before.lastIndexOf("? ") + 2,
      before.lastIndexOf("\n") + 1,
      0
    );

    const prevCite = [...before.matchAll(/\[\d+\]/g)].pop();
    const lastCiteEnd = prevCite ? prevCite.index + prevCite[0].length : 0;

    const clauseStart = Math.max(lastPunct, lastCiteEnd);
    const fragment = response.slice(clauseStart, pos).trim();

    if (fragment) {
      if (!fragmentsMap.has(citeNum)) fragmentsMap.set(citeNum, []);
      fragmentsMap.get(citeNum).push(fragment);
    }
  }

  const results = [];
  for (const [citeNum, fragments] of fragmentsMap) {
    const chunk = citeNum >= 1 && citeNum <= chunks.length ? chunks[citeNum - 1] : null;
    if (!chunk) continue;

    const sentence = fragments.join(" ").trim();
    const keywords = extractKeywords(sentence);
    const chunkLower = chunk.text.toLowerCase();
    const matches = keywords.filter(w => chunkLower.includes(w));
    const score = keywords.length > 0 ? Math.round((matches.length / keywords.length) * 100) : 0;

    results.push({ citeNum, sentence, chunk, keywords, matches, score });
  }

  return results.sort((a, b) => a.citeNum - b.citeNum);
}

function highlightMatches(chunkText, matches) {
  if (!matches.length) return [{ text: chunkText, highlighted: false }];

  const escaped = matches.map(w => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  const re = new RegExp(`(${escaped.join("|")})`, "gi");
  const parts = [];
  let last = 0;
  let m;

  while ((m = re.exec(chunkText)) !== null) {
    if (m.index > last) parts.push({ text: chunkText.slice(last, m.index), highlighted: false });
    parts.push({ text: m[0], highlighted: true });
    last = m.index + m[0].length;
  }
  if (last < chunkText.length) parts.push({ text: chunkText.slice(last), highlighted: false });
  return parts;
}

// ── Eval score card ────────────────────────────────────────────────────────────

const ScoreCard = ({ label, value, desc }) => {
  const pct = Math.round((value ?? 0) * 100);
  const color = pct >= 70 ? colors.green : pct >= 45 ? colors.yellow : colors.red;
  return (
    <div style={{
      background: colors.bgCard, border: `1px solid ${color}40`,
      borderRadius: 6, padding: "10px 14px",
    }}>
      <div style={{ fontFamily: font, fontSize: 10, color: colors.textMuted, marginBottom: 4 }}>{label}</div>
      <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 4 }}>
        <div style={{ flex: 1, height: 5, background: colors.border, borderRadius: 3, overflow: "hidden" }}>
          <div style={{ width: `${pct}%`, height: "100%", background: color, borderRadius: 3, transition: "width 0.8s" }} />
        </div>
        <span style={{ fontFamily: font, fontSize: 13, color, fontWeight: 700 }}>{pct}%</span>
      </div>
      {desc && (
        <div style={{ fontFamily: font, fontSize: 9, color: colors.textMuted, lineHeight: 1.4 }}>{desc}</div>
      )}
    </div>
  );
};

// ── Component ──────────────────────────────────────────────────────────────────

const GenerateStage = ({
  retrievedChunks,
  generatedResponse,
  genMeta,
  isGenerating,
  onGenerate,
  evaluation,
  isEvaluating,
  onEvaluate,
  latency,
  config,
}) => {
  const [showGrounding, setShowGrounding] = useState(false);

  const groundingData = useMemo(
    () =>
      generatedResponse && retrievedChunks.length
        ? buildGroundingData(generatedResponse, retrievedChunks)
        : [],
    [generatedResponse, retrievedChunks]
  );

  return (
    <div>
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 8 }}>
        <SectionTitle
          title="Grounded Generation"
          subtitle="Generate answers using retrieved context with citations."
        />
        <div style={{ display: "flex", gap: 8, alignItems: "center", marginBottom: 16 }}>
          {config?.streaming && (
            <span style={{
              fontFamily: font, fontSize: 9, fontWeight: 700, color: colors.green,
              background: `${colors.green}18`, border: `1px solid ${colors.green}40`,
              borderRadius: 3, padding: "2px 7px",
            }}>
              SSE STREAMING
            </span>
          )}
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
      </div>

      {/* Low-relevance warning banner */}
      {genMeta && genMeta.isRelevant === false && (
        <div style={{
          background: `${colors.yellow}18`, border: `1px solid ${colors.yellow}60`,
          borderRadius: 6, padding: "10px 14px", marginBottom: 12,
          fontFamily: font, fontSize: 12, color: colors.yellow,
          display: "flex", alignItems: "center", gap: 8,
        }}>
          <span style={{ fontSize: 16 }}>⚠</span>
          <span>
            <strong>Low relevance detected.</strong> The retrieved chunks are not semantically
            close to your query (cosine &lt; 0.40). The response may not be grounded in the
            knowledge base.
          </span>
        </div>
      )}

      {/* Model info + generate button */}
      <div style={{ display: "flex", gap: 12, marginBottom: 16, alignItems: "center", flexWrap: "wrap" }}>
        <span style={{ fontFamily: font, fontSize: 13, color: colors.textDim }}>Model:</span>
        <Badge text={genMeta?.model || "gemini-2.5-flash"} color={colors.purple} />
        <span style={{ fontFamily: font, fontSize: 13, color: colors.textDim, marginLeft: 8 }}>
          Context Chunks:
        </span>
        <Badge text={String(retrievedChunks.length)} color={colors.blue} />
        {!isGenerating && !generatedResponse && (
          <button
            onClick={onGenerate}
            disabled={retrievedChunks.length === 0}
            style={{
              fontFamily: font, fontSize: 13, background: colors.green, color: "#000",
              border: "none", borderRadius: 6, padding: "8px 20px",
              cursor: "pointer", fontWeight: 700, marginLeft: "auto",
            }}
          >
            Generate Response
          </button>
        )}
        {generatedResponse && !isGenerating && (
          <button
            onClick={onGenerate}
            style={{
              fontFamily: font, fontSize: 12, background: "transparent",
              color: colors.textDim, border: `1px solid ${colors.border}`,
              borderRadius: 6, padding: "6px 14px", cursor: "pointer", marginLeft: "auto",
            }}
          >
            ↺ Regenerate
          </button>
        )}
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 20 }}>
        {/* Left — Retrieved context */}
        <div>
          <div style={{
            fontFamily: font, fontSize: 11, color: colors.textMuted,
            textTransform: "uppercase", letterSpacing: 2, marginBottom: 8,
          }}>
            Retrieved Context
          </div>
          <div style={{ maxHeight: 350, overflowY: "auto" }}>
            {retrievedChunks.map((c, i) => (
              <div
                key={c.id}
                style={{
                  background: `${colors.blue}10`, border: `1px solid ${colors.blue}30`,
                  borderRadius: 4, padding: 12, marginBottom: 8,
                }}
              >
                <span style={{ fontFamily: font, fontSize: 12, color: colors.blue, fontWeight: 700 }}>
                  [{i + 1}]{" "}
                </span>
                <span style={{ fontFamily: font, fontSize: 11, color: colors.textDim }}>
                  {c.document}
                </span>
                <div style={{
                  fontFamily: font, fontSize: 11, color: colors.text,
                  lineHeight: 1.5, marginTop: 6, whiteSpace: "pre-wrap",
                }}>
                  {c.text}
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Right — Generated response */}
        <div>
          <div style={{
            fontFamily: font, fontSize: 11, color: colors.textMuted,
            textTransform: "uppercase", letterSpacing: 2, marginBottom: 8,
          }}>
            Generated Response
            {isGenerating && config?.streaming && (
              <span style={{
                fontFamily: font, fontSize: 9, color: colors.green,
                marginLeft: 8, fontWeight: 700,
              }}>
                ● streaming
              </span>
            )}
          </div>
          <div style={{
            background: colors.bgCard, border: `1px solid ${colors.border}`,
            borderRadius: 8, padding: 16, minHeight: 150,
          }}>
            {generatedResponse ? (
              <div style={{ fontFamily: font, fontSize: 13, color: colors.text, lineHeight: 1.8 }}>
                {generatedResponse.split(/(\[\d+\])/).map((part, i) => {
                  if (/^\[\d+\]$/.test(part)) {
                    return (
                      <span key={i} style={{
                        background: `${colors.blue}30`, color: colors.blue,
                        padding: "1px 6px", borderRadius: 3, fontSize: 11, fontWeight: 700,
                      }}>
                        {part}
                      </span>
                    );
                  }
                  return <span key={i}>{part}</span>;
                })}
                {isGenerating && (
                  <span style={{
                    display: "inline-block", width: 8, height: 16,
                    background: colors.green, marginLeft: 2,
                    animation: "blink 1s infinite",
                  }} />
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
                  <div style={{ flex: 1, height: 8, background: colors.border, borderRadius: 4, overflow: "hidden" }}>
                    <div style={{
                      width: `${genMeta.confidence}%`, height: "100%",
                      background: genMeta.confidence > 70 ? colors.green : colors.yellow,
                      borderRadius: 4, transition: "width 1s",
                    }} />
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

      {/* ── Citation Grounding Panel ───────────────────────────── */}
      {generatedResponse && groundingData.length > 0 && (
        <div style={{ marginTop: 20 }}>
          <button
            onClick={() => setShowGrounding(v => !v)}
            style={{
              fontFamily: font, fontSize: 12, background: "transparent",
              border: `1px solid ${colors.border}`, color: colors.textDim,
              borderRadius: 6, padding: "6px 14px", cursor: "pointer",
              display: "flex", alignItems: "center", gap: 8,
            }}
          >
            <span style={{ color: colors.green, fontSize: 14 }}>◈</span>
            {showGrounding ? "Hide" : "Verify"} Citation Grounding
            <span style={{ color: colors.textMuted, fontSize: 11 }}>
              — {groundingData.length} citation{groundingData.length !== 1 ? "s" : ""} used
            </span>
          </button>

          {showGrounding && (
            <div style={{
              marginTop: 12, background: colors.bgCard,
              border: `1px solid ${colors.border}`, borderRadius: 8, padding: 16,
            }}>
              <div style={{
                fontFamily: font, fontSize: 10, color: colors.textMuted,
                textTransform: "uppercase", letterSpacing: 2, marginBottom: 14,
              }}>
                Keyword overlap — response sentence vs cited chunk (green = matched, strikethrough = not found)
              </div>

              {groundingData.map(({ citeNum, sentence, chunk, keywords, matches, score }) => {
                const scoreColor = score >= 60 ? colors.green : score >= 35 ? colors.yellow : colors.red;
                const chunkParts = highlightMatches(chunk.text, matches);

                return (
                  <div key={citeNum} style={{
                    marginBottom: 16, border: `1px solid ${scoreColor}50`,
                    borderRadius: 6, overflow: "hidden",
                  }}>
                    <div style={{
                      background: `${scoreColor}10`, padding: "8px 14px",
                      display: "flex", alignItems: "center", gap: 12,
                      borderBottom: `1px solid ${scoreColor}30`, flexWrap: "wrap",
                    }}>
                      <span style={{
                        fontFamily: font, fontSize: 12, fontWeight: 700, color: colors.blue,
                        background: `${colors.blue}20`, padding: "1px 8px", borderRadius: 3,
                      }}>
                        [{citeNum}]
                      </span>
                      <div style={{ display: "flex", alignItems: "center", gap: 8, flex: 1, minWidth: 160 }}>
                        <div style={{
                          flex: 1, maxWidth: 140, height: 6, background: colors.border,
                          borderRadius: 3, overflow: "hidden",
                        }}>
                          <div style={{
                            width: `${score}%`, height: "100%", background: scoreColor,
                            borderRadius: 3, transition: "width 0.6s",
                          }} />
                        </div>
                        <span style={{ fontFamily: font, fontSize: 12, color: scoreColor, fontWeight: 700 }}>
                          {score}%
                        </span>
                        <span style={{ fontFamily: font, fontSize: 11, color: colors.textMuted }}>
                          keyword overlap
                        </span>
                      </div>
                      <span style={{ fontFamily: font, fontSize: 11, color: colors.textDim }}>
                        {chunk.document} · {chunk.id}
                      </span>
                    </div>

                    <div style={{
                      padding: "12px 14px", display: "grid",
                      gridTemplateColumns: "1fr 1fr", gap: 12,
                    }}>
                      <div>
                        <div style={{
                          fontFamily: font, fontSize: 10, color: colors.textMuted,
                          textTransform: "uppercase", letterSpacing: 1.5, marginBottom: 6,
                        }}>
                          Response sentence
                        </div>
                        <div style={{
                          fontFamily: font, fontSize: 12, color: colors.text,
                          lineHeight: 1.6, background: `${colors.border}30`,
                          padding: 8, borderRadius: 4, border: `1px solid ${colors.border}`,
                        }}>
                          {sentence}
                        </div>
                        <div style={{ marginTop: 8, display: "flex", flexWrap: "wrap", gap: 4 }}>
                          {matches.map(w => (
                            <span key={w} style={{
                              fontFamily: font, fontSize: 10,
                              background: `${colors.green}20`, color: colors.green,
                              padding: "2px 7px", borderRadius: 3, border: `1px solid ${colors.green}40`,
                            }}>
                              {w}
                            </span>
                          ))}
                          {keywords.filter(w => !matches.includes(w)).map(w => (
                            <span key={w} style={{
                              fontFamily: font, fontSize: 10, background: "transparent",
                              color: colors.textMuted, padding: "2px 7px", borderRadius: 3,
                              border: `1px solid ${colors.border}`, textDecoration: "line-through",
                            }}>
                              {w}
                            </span>
                          ))}
                        </div>
                      </div>

                      <div>
                        <div style={{
                          fontFamily: font, fontSize: 10, color: colors.textMuted,
                          textTransform: "uppercase", letterSpacing: 1.5, marginBottom: 6,
                        }}>
                          Cited chunk (full)
                        </div>
                        <div style={{
                          fontFamily: font, fontSize: 11, color: colors.text, lineHeight: 1.7,
                          background: `${colors.border}30`, padding: 8, borderRadius: 4,
                          border: `1px solid ${colors.border}`, whiteSpace: "pre-wrap",
                        }}>
                          {chunkParts.map((p, i) =>
                            p.highlighted ? (
                              <mark key={i} style={{
                                background: `${colors.green}35`, color: colors.green,
                                fontWeight: 700, borderRadius: 2, padding: "0 1px",
                              }}>
                                {p.text}
                              </mark>
                            ) : (
                              <span key={i}>{p.text}</span>
                            )
                          )}
                        </div>
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}

      {/* ── LLM Evaluation Panel ────────────────────────────────── */}
      {onEvaluate && generatedResponse && (
        <div style={{
          marginTop: 20, background: colors.bgCard,
          border: `1px solid ${colors.border}`, borderRadius: 8, padding: 16,
        }}>
          <div style={{
            display: "flex", alignItems: "center", justifyContent: "space-between",
            marginBottom: 14, flexWrap: "wrap", gap: 8,
          }}>
            <div>
              <div style={{
                fontFamily: font, fontSize: 10, color: colors.textMuted,
                textTransform: "uppercase", letterSpacing: 2, marginBottom: 2,
              }}>
                LLM Evaluation
              </div>
              <div style={{ fontFamily: font, fontSize: 11, color: colors.textDim }}>
                Answer Relevancy · Context Precision · Faithfulness — powered by Gemini Judge
              </div>
              {isEvaluating && (
                <div style={{ fontFamily: font, fontSize: 10, color: colors.textMuted, marginTop: 4 }}>
                  Running 3 metrics sequentially to respect rate limits — ~45s
                </div>
              )}
            </div>
            {!evaluation && (
              <button
                onClick={onEvaluate}
                disabled={isEvaluating}
                style={{
                  fontFamily: font, fontSize: 12,
                  background: isEvaluating ? "transparent" : `${colors.purple}20`,
                  color: colors.purple, border: `1px solid ${colors.purple}50`,
                  borderRadius: 6, padding: "7px 16px", cursor: "pointer", fontWeight: 600,
                }}
              >
                {isEvaluating ? "Evaluating…" : "▶ Run Evaluation"}
              </button>
            )}
          </div>

          {evaluation?.error && (
            <div style={{ fontFamily: font, fontSize: 12, color: colors.red }}>
              Evaluation error: {evaluation.error}
            </div>
          )}

          {evaluation && !evaluation.error && (
            <>
              <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 10 }}>
                <ScoreCard
                  label="Answer Relevancy"
                  value={evaluation.answer_relevance}
                  desc="How well the response addresses the query (Gemini Judge)"
                />
                <ScoreCard
                  label="Context Precision"
                  value={evaluation.context_relevance}
                  desc="Fraction of retrieved context that is actually useful (Gemini Judge)"
                />
                <ScoreCard
                  label="Faithfulness"
                  value={evaluation.groundedness}
                  desc="Response claims are grounded in the retrieved context (Gemini Judge)"
                />
                <ScoreCard
                  label="Eval Score"
                  value={evaluation.eval_score}
                  desc="Mean of Answer Relevancy · Context Precision · Faithfulness"
                />
              </div>

              {/* Per-chunk context relevance breakdown */}
              {evaluation.context_relevance_per_chunk?.length > 0 && (
                <div style={{
                  marginTop: 14, background: `${colors.border}20`,
                  border: `1px solid ${colors.border}`, borderRadius: 6, padding: "10px 14px",
                }}>
                  <div style={{
                    fontFamily: font, fontSize: 10, color: colors.textMuted,
                    textTransform: "uppercase", letterSpacing: 2, marginBottom: 10,
                  }}>
                    Context Relevance — Per Chunk
                  </div>
                  <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                    {evaluation.context_relevance_per_chunk.map((rel, i) => {
                      const chunk = retrievedChunks[i];
                      const isRelevant = rel === 1;
                      const color = isRelevant ? colors.green : colors.red;
                      return (
                        <div key={i} style={{
                          display: "flex", alignItems: "flex-start", gap: 10,
                          background: `${color}08`, border: `1px solid ${color}25`,
                          borderRadius: 4, padding: "7px 10px",
                        }}>
                          <span style={{
                            fontFamily: font, fontSize: 11, fontWeight: 700,
                            color: color, flexShrink: 0, marginTop: 1,
                          }}>
                            {isRelevant ? "✓" : "✗"}
                          </span>
                          <div style={{ flex: 1, minWidth: 0 }}>
                            <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 3 }}>
                              <span style={{
                                fontFamily: font, fontSize: 10, fontWeight: 700, color: colors.blue,
                              }}>
                                [{i + 1}]
                              </span>
                              {chunk && (
                                <span style={{ fontFamily: font, fontSize: 10, color: colors.textMuted }}>
                                  {chunk.document} · {chunk.id}
                                </span>
                              )}
                              <span style={{
                                fontFamily: font, fontSize: 9, fontWeight: 700,
                                color, background: `${color}20`,
                                border: `1px solid ${color}40`,
                                borderRadius: 3, padding: "1px 6px", marginLeft: "auto",
                              }}>
                                {isRelevant ? "RELEVANT" : "NOT RELEVANT"}
                              </span>
                            </div>
                            {chunk && (
                              <div style={{
                                fontFamily: font, fontSize: 10, color: colors.textDim,
                                lineHeight: 1.4,
                                overflow: "hidden", textOverflow: "ellipsis",
                                display: "-webkit-box", WebkitLineClamp: 2,
                                WebkitBoxOrient: "vertical",
                              }}>
                                {chunk.text}
                              </div>
                            )}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}

              <div style={{ display: "flex", justifyContent: "flex-end", marginTop: 10, gap: 8 }}>
                {evaluation.latency_ms != null && (
                  <span style={{ fontFamily: font, fontSize: 10, color: colors.textMuted }}>
                    Evaluation latency: {evaluation.latency_ms}ms
                  </span>
                )}
                <button
                  onClick={onEvaluate}
                  disabled={isEvaluating}
                  style={{
                    fontFamily: font, fontSize: 11, background: "transparent",
                    color: colors.textMuted, border: `1px solid ${colors.border}`,
                    borderRadius: 4, padding: "3px 10px", cursor: "pointer",
                  }}
                >
                  ↺ Re-evaluate
                </button>
              </div>
            </>
          )}
        </div>
      )}
    </div>
  );
};

export default GenerateStage;
