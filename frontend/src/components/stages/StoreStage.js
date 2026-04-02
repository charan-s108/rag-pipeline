// ============================================================
// StoreStage.js — Stage 04: Vector Store (HNSW Index)
// ============================================================

import React from "react";
import { font, colors } from "../../styles/theme";
import { SectionTitle, StatBox, Badge } from "../ui";

const StoreStage = ({ documents, chunks, vectors, latency }) => {
  return (
    <div>
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 8 }}>
        <SectionTitle
          title="Vector Store"
          subtitle="HNSW index for efficient similarity search."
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

      {/* Stats row */}
      <div style={{ display: "flex", gap: 12, marginBottom: 16 }}>
        <StatBox label="Documents" value={new Set(vectors.map((v) => v.document)).size} color={colors.text} />
        <StatBox label="Chunks" value={chunks.length} color={colors.cyan} />
        <StatBox label="Vectors" value={vectors.length} color={colors.green} />
      </div>

      {/* Index configuration */}
      <div style={{
        background: colors.bgCard, border: `1px solid ${colors.border}`,
        borderRadius: 8, padding: 16, marginBottom: 16,
      }}>
        <div style={{
          fontFamily: font, fontSize: 11, color: colors.textMuted,
          textTransform: "uppercase", letterSpacing: 2, marginBottom: 10,
        }}>
          Index Configuration
        </div>
        <div style={{ display: "flex", gap: 12, flexWrap: "wrap" }}>
          {[["algorithm","HNSW"], ["metric","cosine"], ["efConstruction","200"]].map(([k,v]) => (
            <div key={k} style={{ display: "flex", gap: 8, alignItems: "center" }}>
              <Badge text={k} color={colors.purple} />
              <Badge text={v} color={colors.green} />
            </div>
          ))}
        </div>
      </div>

      {/* Indexed vectors table */}
      {vectors.length > 0 && (
        <div>
          <div style={{
            fontFamily: font, fontSize: 11, color: colors.textMuted,
            textTransform: "uppercase", letterSpacing: 2, marginBottom: 8,
          }}>
            Indexed Vectors
          </div>
          <div style={{ overflowX: "auto", maxHeight: 400, overflowY: "auto" }}>
            <table style={{ width: "100%", fontFamily: font, fontSize: 12, borderCollapse: "collapse" }}>
              <thead>
                <tr style={{ borderBottom: `1px solid ${colors.border}` }}>
                  {["ID", "Document", "Chunk", "Dims"].map((h) => (
                    <th key={h} style={{
                      textAlign: "left", padding: "8px 12px", color: colors.textMuted,
                      fontSize: 11, textTransform: "uppercase", letterSpacing: 1,
                      position: "sticky", top: 0, background: colors.bg,
                    }}>
                      {h}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {vectors.map((v) => (
                  <tr key={v.id} style={{ borderBottom: `1px solid ${colors.border}10` }}>
                    <td style={{ padding: "8px 12px", color: colors.textDim }}>{v.id.slice(0, 14)}…</td>
                    <td style={{ padding: "8px 12px", color: colors.text }}>{v.document}</td>
                    <td style={{ padding: "8px 12px", color: colors.cyan }}>{v.chunk}</td>
                    <td style={{ padding: "8px 12px", color: colors.textDim }}>{v.dims}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
};

export default StoreStage;
