// ============================================================
// LogLine.js — Single timestamped log entry for terminal views
// ============================================================

import React from "react";
import { colors } from "../styles/theme";

const LogLine = ({ time, text, color = colors.text }) => (
  <div style={{ display: "flex", gap: 8 }}>
    <span style={{ color: colors.textMuted, flexShrink: 0 }}>[{time}]</span>
    <span style={{ color, wordBreak: "break-all" }}>{text}</span>
  </div>
);

export default LogLine;
