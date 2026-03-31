// ============================================================
// ui.js — Shared UI primitives: SectionTitle, StatBox, Badge
// ============================================================

import React from "react";
import { font, colors } from "../styles/theme";

export const SectionTitle = ({ title, subtitle }) => (
  <div style={{ marginBottom: 16 }}>
    <h2
      style={{
        fontFamily: font,
        fontSize: 20,
        fontWeight: 700,
        color: colors.text,
        margin: 0,
        letterSpacing: 1,
      }}
    >
      {title}
    </h2>
    <p style={{ fontFamily: font, fontSize: 12, color: colors.textDim, margin: "4px 0 0" }}>
      {subtitle}
    </p>
  </div>
);

export const StatBox = ({ label, value, color = colors.cyan }) => (
  <div
    style={{
      background: colors.bgCard,
      border: `1px solid ${colors.border}`,
      borderRadius: 8,
      padding: "16px 24px",
      textAlign: "center",
      flex: 1,
    }}
  >
    <div style={{ fontSize: 32, fontWeight: 800, color, fontFamily: font }}>{value}</div>
    <div
      style={{
        fontSize: 10,
        color: colors.textMuted,
        fontFamily: font,
        textTransform: "uppercase",
        letterSpacing: 2,
        marginTop: 4,
      }}
    >
      {label}
    </div>
  </div>
);

export const Badge = ({ text, color = colors.purple }) => (
  <span
    style={{
      background: `${color}20`,
      color,
      padding: "2px 10px",
      borderRadius: 4,
      fontSize: 12,
      fontFamily: font,
      fontWeight: 600,
      border: `1px solid ${color}30`,
    }}
  >
    {text}
  </span>
);
