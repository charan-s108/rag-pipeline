// ============================================================
// IngestionStage.js — Stage 01: Document Ingestion
// ============================================================

import React from "react";
import { font, colors } from "../../styles/theme";
import { SectionTitle } from "../ui";
import TerminalWindow from "../TerminalWindow";
import LogLine from "../LogLine";

const IngestionStage = ({ documents, logs }) => {
  return (
    <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 20, minHeight: 300 }}>
      {/* Left — Upload area + uploaded docs */}
      <div>
        <SectionTitle
          title="Document Ingestion"
          subtitle="Upload documents for processing. Supports .txt, .pdf, .csv formats."
        />
        <div
          style={{
            border: `2px dashed ${colors.border}`,
            borderRadius: 8,
            padding: 40,
            textAlign: "center",
            marginBottom: 16,
            background: `${colors.bgCard}80`,
          }}
        >
          <div style={{ fontSize: 28, color: colors.cyan, marginBottom: 8 }}>+</div>
          <div style={{ fontFamily: font, fontSize: 13, color: colors.textDim }}>
            Drop files here or click to upload
          </div>
          <div style={{ fontFamily: font, fontSize: 11, color: colors.textMuted, marginTop: 4 }}>
            .txt .pdf .csv
          </div>
        </div>

        {Object.keys(documents).length > 0 && (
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
              Uploaded Documents
            </div>
            {Object.values(documents).map((doc) => (
              <div
                key={doc.name}
                style={{
                  background: colors.bgCard,
                  border: `1px solid ${colors.border}`,
                  borderLeft: `3px solid ${colors.green}`,
                  borderRadius: 4,
                  padding: "10px 14px",
                  marginBottom: 6,
                }}
              >
                <div style={{ fontFamily: font, fontSize: 13, color: colors.text, fontWeight: 600 }}>
                  {doc.name}
                </div>
                <div style={{ fontFamily: font, fontSize: 11, color: colors.textMuted }}>
                  {(doc.size / 1024).toFixed(2)} KB | {doc.lines} lines
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Right — Terminal logs */}
      <div>
        <TerminalWindow title="ingestion.log" maxH="350px">
          {logs.map((l, i) => (
            <LogLine key={i} {...l} />
          ))}
        </TerminalWindow>
      </div>
    </div>
  );
};

export default IngestionStage;
