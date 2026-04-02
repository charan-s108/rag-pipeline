// ============================================================
// IngestionStage.js — Stage 01: Document Ingestion (v2)
// Supports real file upload (PDF/TXT/CSV) via drag-and-drop or click.
// ============================================================

import React, { useRef, useState } from "react";
import { font, colors } from "../../styles/theme";
import { SectionTitle } from "../ui";
import TerminalWindow from "../TerminalWindow";
import LogLine from "../LogLine";

const IngestionStage = ({ documents, logs, onFileUpload, isProcessing, latency }) => {
  const fileInputRef = useRef(null);
  const [isDragging, setIsDragging] = useState(false);

  const handleFiles = (files) => {
    if (!onFileUpload || isProcessing) return;
    Array.from(files).forEach((f) => onFileUpload(f));
  };

  const onDrop = (e) => {
    e.preventDefault();
    setIsDragging(false);
    handleFiles(e.dataTransfer.files);
  };

  const onDragOver = (e) => {
    e.preventDefault();
    setIsDragging(true);
  };

  const onDragLeave = () => setIsDragging(false);

  return (
    <div>
      {/* Header row — above the grid */}
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 8 }}>
        <SectionTitle
          title="Document Ingestion"
          subtitle="Upload documents for processing. Supports .txt, .pdf, .csv formats."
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

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 20, minHeight: 300 }}>
      {/* Left — Upload area + doc list */}
      <div>

        {/* Drop zone */}
        <div
          onClick={() => !isProcessing && fileInputRef.current?.click()}
          onDrop={onDrop}
          onDragOver={onDragOver}
          onDragLeave={onDragLeave}
          style={{
            border: `2px dashed ${isDragging ? colors.cyan : colors.border}`,
            borderRadius: 8,
            padding: 40,
            textAlign: "center",
            marginBottom: 16,
            background: isDragging ? `${colors.cyan}10` : `${colors.bgCard}80`,
            cursor: isProcessing ? "not-allowed" : "pointer",
            transition: "all 0.15s ease",
            opacity: isProcessing ? 0.6 : 1,
          }}
        >
          <div style={{ fontSize: 28, color: colors.cyan, marginBottom: 8 }}>
            {isProcessing ? "⏳" : "+"}
          </div>
          <div style={{ fontFamily: font, fontSize: 13, color: colors.textDim }}>
            {isProcessing ? "Processing…" : "Drop files here or click to upload"}
          </div>
          <div style={{ fontFamily: font, fontSize: 11, color: colors.textMuted, marginTop: 4 }}>
            .txt · .pdf · .csv · max 10 MB
          </div>
        </div>

        {/* Hidden file input */}
        <input
          ref={fileInputRef}
          type="file"
          accept=".txt,.pdf,.csv"
          multiple
          style={{ display: "none" }}
          onChange={(e) => handleFiles(e.target.files)}
        />

        {/* Document list */}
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
              Loaded Documents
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
                <div
                  style={{ fontFamily: font, fontSize: 13, color: colors.text, fontWeight: 600 }}
                >
                  {doc.name}
                </div>
                <div style={{ fontFamily: font, fontSize: 11, color: colors.textMuted }}>
                  {((doc.size || 0) / 1024).toFixed(1)} KB
                  {doc.lines ? ` · ${doc.lines} lines` : ""}
                  {doc.metadata?.type ? ` · ${doc.metadata.type.toUpperCase()}` : ""}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Right — Terminal logs */}
      <div>
        <TerminalWindow title="ingestion.log" maxH="380px">
          {logs.map((l, i) => (
            <LogLine key={i} {...l} />
          ))}
        </TerminalWindow>
      </div>
    </div>
    </div>
  );
};

export default IngestionStage;
