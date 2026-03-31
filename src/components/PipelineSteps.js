// ============================================================
// PipelineSteps.js — Top navigation showing pipeline progress
// NOW CLICKABLE: users can navigate to any completed or current stage
// ============================================================

import React from "react";
import { font, colors } from "../styles/theme";

const STEPS = [
  { num: "01", label: "Ingest" },
  { num: "02", label: "Chunk" },
  { num: "03", label: "Embed" },
  { num: "04", label: "Store" },
  { num: "05", label: "Retrieve" },
  { num: "06", label: "Generate" },
  { num: "07", label: "Dashboard" },
];

const PipelineSteps = ({ activeStep, completedSteps, highestUnlocked, onStepClick }) => {
  return (
    <div
      style={{
        display: "flex",
        alignItems: "center",
        gap: 4,
        padding: "12px 0",
        overflowX: "auto",
        flexWrap: "wrap",
        justifyContent: "center",
      }}
    >
      {STEPS.map((s, i) => {
        const isCompleted = completedSteps.includes(i);
        const isActive = activeStep === i;
        const isClickable = isCompleted || i <= highestUnlocked;

        // Border color logic
        let borderColor = colors.border;
        if (isActive && isCompleted) {
          borderColor = colors.borderGreen;
        } else if (isActive) {
          borderColor = colors.borderBlue;
        } else if (isCompleted) {
          borderColor = colors.borderGreen;
        }

        // Size: active tab is bigger, completed is medium, rest is small
        let size;
        if (isActive) {
          size = { padding: "10px 18px" };
        } else if (isCompleted) {
          size = { padding: "8px 14px" };
        } else {
          size = { padding: "6px 10px" };
        }

        // Background glow for active tab
        let background = "transparent";
        if (isActive && isCompleted) {
          background = `${colors.green}10`;
        } else if (isActive) {
          background = `${colors.blue}10`;
        }

        return (
          <React.Fragment key={i}>
            <div
              onClick={() => isClickable && onStepClick(i)}
              style={{
                border: `2px solid ${borderColor}`,
                borderRadius: 6,
                ...size,
                display: "flex",
                flexDirection: "column",
                alignItems: "center",
                gap: 2,
                background,
                transition: "all 0.3s",
                position: "relative",
                minWidth: 60,
                cursor: isClickable ? "pointer" : "default",
                opacity: isClickable ? 1 : 0.5,
                // Active tab gets a subtle box shadow
                boxShadow: isActive
                  ? `0 0 12px ${isCompleted ? colors.green : colors.blue}25`
                  : "none",
              }}
            >
              <span
                style={{
                  fontSize: 10,
                  color: isCompleted ? colors.green : isActive ? colors.blue : colors.textMuted,
                  fontFamily: font,
                }}
              >
                {s.num}
              </span>
              <span
                style={{
                  fontSize: 12,
                  color: isCompleted ? colors.green : isActive ? colors.text : colors.textMuted,
                  fontFamily: font,
                  fontWeight: 600,
                }}
              >
                {s.label}
              </span>

              {/* Tick below completed steps */}
              {isCompleted && (
                <span
                  style={{
                    color: colors.green,
                    fontSize: 14,
                    position: "absolute",
                    bottom: -18,
                  }}
                >
                  ✓
                </span>
              )}

              {/* Active dot indicator below current viewing tab */}
              {isActive && !isCompleted && (
                <span
                  style={{
                    position: "absolute",
                    bottom: -18,
                    width: 6,
                    height: 6,
                    borderRadius: "50%",
                    background: colors.blue,
                    boxShadow: `0 0 6px ${colors.blue}`,
                  }}
                />
              )}
            </div>
            {i < STEPS.length - 1 && (
              <span style={{ color: colors.textMuted, fontSize: 12, fontFamily: font }}>→</span>
            )}
          </React.Fragment>
        );
      })}
    </div>
  );
};

export default PipelineSteps;
