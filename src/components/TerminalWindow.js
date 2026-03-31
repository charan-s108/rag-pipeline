// ============================================================
// TerminalWindow.js — macOS-style terminal component
// ============================================================

import React, { useEffect, useRef } from "react";
import { font, colors } from "../styles/theme";

const TerminalWindow = ({ children, title = "terminal", maxH = "300px" }) => {
  const ref = useRef(null);

  useEffect(() => {
    if (ref.current) ref.current.scrollTop = ref.current.scrollHeight;
  });

  return (
    <div
      style={{
        border: `1px solid ${colors.termBorder}`,
        borderRadius: 8,
        overflow: "hidden",
        background: colors.termBg,
      }}
    >
      {/* Traffic light dots */}
      <div
        style={{
          display: "flex",
          alignItems: "center",
          gap: 6,
          padding: "8px 12px",
          background: "#111317",
          borderBottom: `1px solid ${colors.termBorder}`,
        }}
      >
        <div style={{ width: 10, height: 10, borderRadius: "50%", background: colors.orange }} />
        <div style={{ width: 10, height: 10, borderRadius: "50%", background: colors.yellow }} />
        <div style={{ width: 10, height: 10, borderRadius: "50%", background: colors.green }} />
        <span style={{ marginLeft: 8, fontSize: 11, color: colors.textMuted, fontFamily: font }}>
          {title}
        </span>
      </div>

      {/* Terminal body */}
      <div
        ref={ref}
        style={{
          padding: 12,
          maxHeight: maxH,
          overflowY: "auto",
          fontFamily: font,
          fontSize: 12,
          lineHeight: 1.6,
        }}
      >
        {children}
      </div>
    </div>
  );
};

export default TerminalWindow;
