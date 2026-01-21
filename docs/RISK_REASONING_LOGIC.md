# Risk Reasoning Logic Document

## Crowd Safety Monitoring System — Day-1 Hackathon Deliverable

**Version:** 1.0  
**Date:** January 2026  
**Author:** Crowd Safety Monitoring System Team

---

## 1. Risk Score Formulation

### Overview
The system computes a **Risk Score (0-100)** from five normalized, weighted signals. This replaces direct LOW/MEDIUM/HIGH classification with a quantitative, explainable score.

### Formula
```
Risk Score = Σ (signal_normalized × weight × 100)
```

Where each signal is:
1. Normalized to 0-1 range
2. Multiplied by its weight (sum of weights = 1.0)
3. Scaled to 0-100 contribution

### Risk Level Mapping
| Score Range | Risk Level |
|-------------|------------|
| 0–30        | LOW        |
| 31–70       | MEDIUM     |
| 71–100      | HIGH       |

---

## 2. Signal Weights and Rationale

| Signal | Weight | Rationale |
|--------|--------|-----------|
| **density_change** | 0.25 | Rate of crowd density increase. Primary indicator because rapid gathering precedes dangerous compression. Normalized: 15% change = maximum severity. |
| **motion_speed** | 0.25 | Sudden acceleration or deceleration. Primary indicator because speed transitions signal crowd state changes (panic, surge). Normalized relative to learned baseline. |
| **directional_chaos** | 0.20 | Instability in movement vectors. Signals confusion or panic when crowd directions become random. Uses flow angle entropy (0=aligned, 1=chaotic). |
| **persistence** | 0.15 | Duration of anomaly. Filters transient noise from sustained threats. 10+ consecutive frames = maximum concern. |
| **spread** | 0.15 | Proportion of area affected. Indicates severity scope. 50%+ coverage = maximum concern. |

### Why These Weights?
- **Primary indicators (0.25 each):** Density change and motion speed are the most direct crowd-state signals observable via optical flow.
- **Secondary indicator (0.20):** Directional chaos captures disorder that magnitude alone cannot express.
- **Contextual filters (0.15 each):** Persistence and spread refine severity assessment without dominating the score.

---

## 3. Temporal Stability (Anti-Flicker Logic)

### Problem
Raw per-frame scores can oscillate due to noise, causing distracting alert flicker.

### Solution: Three Mechanisms

1. **Sliding Window Smoothing**  
   - 10-frame weighted moving average
   - Recent frames weighted more heavily
   - Reduces noise while maintaining responsiveness

2. **HIGH Persistence Rule**  
   - HIGH risk must persist for **3+ consecutive frames** before escalation
   - Prevents premature alerts from momentary spikes
   - Example: `"Emerging HIGH (2/3)"` → user sees progress toward confirmation

3. **Cooldown Period**  
   - **5 frames** required before de-escalation from HIGH
   - Prevents alert oscillation during recovery
   - Maintains operator awareness during transition

---

## 4. False Alarm Handling

### Problem
Single-source spikes, camera artifacts, or brief occlusions can trigger false positives.

### Solution: Three Suppression Rules

| Rule | Description | Effect |
|------|-------------|--------|
| **Multi-Signal Agreement** | At least **2 signals** must be elevated (>0.3 normalized) | Prevents single-source false positives |
| **Spike Duration Check** | Ignore spikes lasting **< 2 frames** | Filters camera shake, brief occlusions |
| **Normalization Detection** | Downgrade risk if motion **consistently decreasing** over 5 frames | Prevents sustained high alerts during crowd recovery |

### Suppression Logging
When suppression is applied, the system logs:
- `suppression_applied: true`
- `suppression_reason: "Only 1 signal elevated (need 2)"`

This maintains explainability even when alerts are suppressed.

---

## 5. Confidence Scoring

### Formula
```
Confidence = (Agreement × 0.4) + (Strength × 0.3) + (Consistency × 0.3)
```

| Component | Description |
|-----------|-------------|
| **Agreement** | Proportion of signals elevated (>0.3) |
| **Strength** | Average normalized value of elevated signals |
| **Consistency** | Inverse variance of recent scores (stable = high) |

### Interpretation
| Confidence | Interpretation |
|------------|----------------|
| 0.0–0.3    | Low confidence; monitor only |
| 0.3–0.6    | Moderate confidence; advisory |
| 0.6–1.0    | High confidence; action recommended |

---

## 6. Structured Alert Format

Every MEDIUM/HIGH alert includes:

```
Time: 00:01:42
Risk Score: 72
Risk Level: HIGH
Primary Cause: Rapid crowd acceleration
Supporting Factors:
  - Density increase over threshold
  - Directional instability detected
Confidence: 0.87
```

### Requirements Met
✅ Time  
✅ Risk Score (0-100)  
✅ Risk Level (LOW/MEDIUM/HIGH)  
✅ Primary Cause (from highest contributing signal)  
✅ Supporting Factors (other elevated signals)  
✅ Confidence (0-1, logically derived)  

---

## 7. Constraints Verified

| Constraint | Status |
|------------|--------|
| CPU-only execution | ✅ No GPU required |
| No face/identity logic | ✅ Crowd-level only |
| No UI dashboards | ✅ Terminal-based |
| No manual labeling | ✅ Fully automated |
| Deterministic rules | ✅ No ML, fully explainable |
| Extends previous system | ✅ Integrates with existing pipeline |

---

## 8. Summary

The Risk Reasoning Engine transforms raw anomaly signals into **decision-grade risk assessments** with:

1. **Quantitative scoring** (0-100) from 5 normalized signals
2. **Temporal stability** via smoothing, persistence rules, and cooldown
3. **False alarm suppression** via multi-signal agreement and spike filtering
4. **Full explainability** with primary cause, supporting factors, and confidence
5. **Structured output** matching hackathon specification

This design prioritizes **operator trust** over alert volume — silence is correct when nothing is wrong.
