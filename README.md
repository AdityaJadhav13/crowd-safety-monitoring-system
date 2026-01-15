# Crowd Safety Monitoring System

**Real-Time Crowd Anomaly Detection & Early Warning Engine**

---

**Hack It Out 2.0**  
Problem Statement 1: AI-Based Public Safety Monitoring & Risk Detection System  
Organized by: TCSC – Coding Club Computer Science  
Category: Software | Logic-Centric | Algorithm-Focused

---

## 1. Problem Context

Crowded public environments such as markets, festivals, pilgrimage centers, metro stations, and mass gatherings are inherently high-risk. Safety incidents including panic, stampedes, sudden crowd movement, or accidental falls can escalate within seconds if not detected early.

As highlighted in the **Hack It Out 2.0 Problem Statement 1**, traditional CCTV surveillance depends heavily on manual human monitoring, which is:

- Slow to respond in rapidly changing situations
- Prone to fatigue and human error
- Difficult to scale across multiple camera feeds

The problem statement explicitly requires a **logic-driven AI system** that:

- Analyzes video input (pre-recorded or simulated CCTV)
- Detects abnormal crowd-level behavior
- Classifies risk into predefined levels
- Generates clear, interpretable alerts
- Strictly avoids individual identification or surveillance

**This project is designed exactly within those constraints.**

---

## 2. Real-World Deployment Scenario

During our research, we studied high-footfall public environments in India, particularly pilgrimage and religious sites in Gujarat such as Somnath, Dwarka, Ambaji, and Pavagadh. These locations experience:

- Extreme crowd density during festivals and auspicious days
- Emotional and spiritual crowd dynamics
- Presence of elderly, children, and differently-abled devotees
- Physical bottlenecks (gates, stairs, sanctum entry points)

These environments clearly demonstrate why early crowd-level risk detection is necessary, and they serve as a realistic deployment scenario for validating the system's logic.



---

## 3. What This System Is

This project is a **real-time crowd safety intelligence engine** that operates on video feeds to detect unsafe collective behavior patterns.

**It focuses on:**

- Detecting abnormal increases in crowd density
- Identifying sudden acceleration or panic-like motion
- Detecting chaotic or conflicting movement directions
- Monitoring rapid crowd gathering or dispersal
- Classifying situations into **LOW / MEDIUM / HIGH** risk
- Providing human-readable explanations for every alert

The system functions as a **decision-support tool** for safety operators.

---

## 4. What This System Is Not

This system is **not** a complete crowd management platform.

**It does not attempt to replace:**

- Ticketing or queue management systems
- Traffic or parking control systems
- Mobile applications or kiosks
- Public announcement or communication platforms

Instead, it is intentionally designed as the **safety-critical intelligence core** that such systems can rely on.

> **Positioning logic:**  
> Without early detection of unsafe crowd behavior, downstream systems cannot respond in time. This system provides the early warning layer that enables informed human intervention.

---

## 5. Core Design Philosophy

### Crowd-Level Analysis Only

In dense public gatherings, individual detection is unreliable and ethically sensitive.  
This system therefore treats the crowd as a **collective entity**, analyzing:

- Overall motion magnitude
- Directional coherence vs chaos
- Crowd density and its rate of change

**No individual identities are detected, tracked, or inferred at any stage.**

### Deterministic & Explainable Logic

As required by Hack It Out 2.0, this system is:

- Logic-centric
- Algorithm-focused
- Fully explainable

**Design choices include:**

- No machine learning models
- No black-box inference
- Rule-based thresholds and temporal reasoning
- Statistical deviation analysis
- Clear cause-effect explanations for alerts

**Every alert can be audited and understood by a human operator.**

---

## 6. Ethical & Privacy Compliance

This system strictly follows the ethical constraints defined in the problem statement:

|                  Constraint               | Status |
|-------------------------------------------|--------|
| No face recognition                      | Enforced |
| No individual tracking or identification | Enforced |
| No biometric data collection or storage  | Enforced |
| No personal or demographic information   | Enforced |
| No raw video frames stored               | Enforced |

Only **crowd-level aggregated metrics** are processed.

> **Governance principle:**  
> The system never acts autonomously. It advises humans, who remain fully responsible for decisions.

---

## 7. System Architecture

### Pipeline Block Diagram

```
Video Input
     │
     ▼
┌─────────────────┐
│  VideoReader    │  Read frames from file/camera
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│FramePreprocessor│  Grayscale + Gaussian blur
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ OpticalFlow     │  Dense Farneback optical flow
│ Computer        │  Output: (vx, vy) per pixel
└────────┬────────┘
         │
    ┌────┴────┐
    ▼         ▼
┌────────┐ ┌────────────┐
│ Crowd  │ │ Crowd      │
│ Motion │ │ Density    │
│Analyzer│ │ Estimator  │
│(+ADD-ON│ │ (MOG2)     │
│  1,2)  │ │            │
└───┬────┘ └─────┬──────┘
    │            │
    └─────┬──────┘
          ▼
┌─────────────────┐
│    Temporal     │
│ AnomalyDetector │
│ (+ ADD-ONs 3-8) │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ RiskClassifier  │  Deterministic rules
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  AlertLogger    │  Log & JSON output
└─────────────────┘
```

The architecture is **modular, auditable, and scalable**, and runs locally on CPU-based systems.

---

## 8. ADD-ON Enhancements

The system includes **9 enhancement modules** (ADD-ONs) to improve robustness while preserving interpretability:

| # | ADD-ON | Purpose |
|---|--------|---------|
| 1 | Motion Texture | Detects spatial disorder in crowd motion |
| 2 | Direction Dominance | Identifies conflicting movement directions |
| 3 | Sustained Condition Timer | Differentiates momentary spikes from real risk |
| 4 | Multi-Metric Agreement | Prevents single-signal false alerts |
| 5 | Historical Percentiles | Context-aware statistical thresholds |
| 6 | Zonal Risk Analysis | Localized risk within camera view |
| 7 | Sudden Reversal Detection | Panic-like motion changes |
| 8 | Rolling Baseline | Adaptive baseline across environments |
| 9 | Performance Metrics | FPS, latency, explainability audit |

**All ADD-ONs are:**
- Optional
- Independently tested
- Integrated without breaking core logic

---

## 9. Terminal Output Standard

The system uses a **safety-critical terminal logging standard** with strictly separated modes:

### Demo Mode (Default)

Calm, minimal output designed for judge evaluation and production use.

```
============================================================
CROWD SAFETY MONITORING SYSTEM
============================================================
  Source: /path/to/video.mp4
  FPS: 30.0 | Resolution: 1920x1080
============================================================

[STATUS] Time:   92.3s | FPS:  28.9 | Density:  64% | Risk: MEDIUM
[EVENT] Frame 2784 | Sustained High Density Detected
        ├─ Duration: 1.2s
        ├─ Value: 71%
        └─ Status: EMERGING → SUSTAINED

[ALERT] RISK: HIGH
        Cause: Rapid density increase combined with chaotic motion
        Recommendation: Immediate crowd intervention required

============================================================
PROCESSING COMPLETE
============================================================
  Duration: 184.2s | Frames: 5520
  Alerts: 2 HIGH, 5 MEDIUM
  Log: outputs/alerts.log
============================================================
```

**Output Layers:**
| Layer | Type      |      Frequency     |          Purpose         |
|-------|-----------|--------------------|--------------------------|
| 1     | `[STATUS]`|  Every ~1 second   | System health check      |
| 2     | `[EVENT]` | State changes only | Explain reactions        |
| 3     | `[ALERT]` | MEDIUM/HIGH risk   | Operator action required |

### Test Mode (`--test`)

Detailed verification output for engineering validation.

```
======================================================================
ADD-ON 0: SYSTEM INTEGRATION — VERIFICATION
======================================================================

[TEST 1] Synthetic video generation
  ✓ Expected behavior confirmed
[TEST 2] System initialization
  ✓ Expected behavior confirmed
...

======================================================================
✓ VERIFICATION PASSED
======================================================================
```

---

## 10. Quick Start

### Prerequisites

- Python 3.8 or higher
- OpenCV (`cv2`)
- NumPy

### Installation

```bash
# Navigate to project directory
cd "Crowd Safety Monitoring System"

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Running the System

```bash
# DEMO MODE (default) - Process a video file
python main.py path/to/video.mp4

# DEMO MODE - Run with synthetic demo video
python main.py

# TEST MODE - Engineering verification
python main.py --test
```

---

## 11. Human-in-the-Loop Operation

When an alert is generated:

1. The system outputs a risk level and explanation
2. **No automatic enforcement action is taken**
3. Human authorities decide the response

**Typical responses may include:**

- Crowd redirection
- Temporary access control
- Medical or emergency readiness
- Police or volunteer deployment

This preserves **human judgment, accountability, and cultural sensitivity**.

---

## 12. Handling Errors & Safe Failure Behavior

The system is designed to **fail safely**:

|        Scenario     |                         Handling                                    |
|---------------------|---------------------------------------------------------------------|
| **False positives** | Treated as early warnings; operators may ignore or downgrade alerts |
| **False negatives** | Mitigated using conservative thresholds, sustained-condition logic, and multi-metric agreement |
| **Short or poor-quality video** | Baseline establishment behavior is explicit and transparent |

**Alerts are advisory, not commands.**

---

## 13. Intended Users

This system is suitable for:

- Public safety control rooms
- Police crowd monitoring units
- Event and festival safety teams
- Disaster management authorities

**It is designed to operate:**

- On-premise
- Using existing CCTV infrastructure
- Without cloud dependency

---

## 14. Performance & Practicality

|           Metric           |        Value     |
|-----------------------------------------------|
| Real-time processing       | ~25–35 FPS       |
| Latency                    | ~30 ms per frame |
| Execution                  | CPU-based        |
| GPU required               | No               |
| Cloud required             | No               |

**Cost-effective and scalable.**

---

## 15. Known Limitations

- Assumes fixed CCTV cameras (no PTZ movement)
- Requires reasonable lighting conditions
- Single-camera analysis (multi-camera fusion is future work)

These limitations are **explicit and acceptable** for phased deployment.

---

## 16. Project Structure

```
crowd-safety-monitoring-system/
│
├── main.py                     # Entry point (interactive mode + CLI)
├── utils.py                    # VideoReader, FramePreprocessor, RiskClassifier, AlertLogger
├── config.py                   # Configuration constants
├── terminal_logger.py          # Safety-critical terminal output standard
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
│
├── core/                       # Core detection modules
│   ├── __init__.py
│   ├── optical_flow.py         # Farneback dense optical flow
│   ├── crowd_motion.py         # Motion magnitude & direction analysis
│   ├── crowd_density.py        # MOG2 background subtraction
│   └── anomaly_detection.py    # Temporal baseline & anomaly detection
│
├── addons/                     # Enhancement modules (ADD-ONs 1-9)
│   ├── __init__.py
│   ├── motion_texture.py       # ADD-ON 1: Spatial disorder detection
│   ├── direction_dominance.py  # ADD-ON 2: Movement direction analysis
│   ├── sustained_condition.py  # ADD-ON 3: Persistence tracking
│   ├── multi_metric_agreement.py # ADD-ON 4: Cross-validation
│   ├── historical_percentile.py  # ADD-ON 5: Statistical thresholds
│   ├── zonal_risk.py           # ADD-ON 6: Geographic zone analysis
│   ├── sudden_reversal.py      # ADD-ON 7: Panic/stampede detection
│   ├── rolling_baseline.py     # ADD-ON 8: Adaptive baseline learning
│   └── performance_metrics.py  # ADD-ON 9: Explainability & metrics
│
├── tests/                      # Test suite
│   ├── __init__.py
│   ├── test_imports.py         # Module import verification
│   └── test_*.py               # Integration tests
│
├── docs/                       # Documentation
│   └── addons/                 # ADD-ON documentation
│
├── videos/                     # Demo videos (gitignored)
│   └── README.md               # Video placement instructions
│
└── outputs/                    # Generated logs (gitignored)
    └── .gitkeep
```

---

## 17. Quick Start

```bash
# Clone repository
git clone https://github.com/YOUR_USERNAME/crowd-safety-monitoring-system.git
cd crowd-safety-monitoring-system

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # macOS/Linux

# Install dependencies
pip install -r requirements.txt

# Run interactive mode (select video from menu)
python main.py

# Or run with specific video
python main.py videos/your_video.mp4

# Run system tests
python main.py --test
```

---

## 18. Project Status

| Requirement | Status |
|-------------|--------|
| Core detection pipeline | ✅ Complete |
| All 9 ADD-ON modules | ✅ Complete |
| Console-based alerting | ✅ Complete |
| Interactive video selection | ✅ Complete |
| Explainability & ethics | ✅ Verified |
| Test suite | ✅ All passing |

**Status: ✅ Complete and Ready for Hack It Out 2.0 Submission**

---

## Final Note to Evaluators

This project was built strictly according to the **Hack It Out 2.0 Problem Statement 1**, with emphasis on:

- **Algorithmic thinking** — No black-box ML, fully deterministic rules
- **Ethical AI implementation** — No face recognition, no individual tracking
- **Explainable decision logic** — Every alert includes reasoning
- **Real-world deployability** — Tested with actual crowd footage

---

**Built for Hack It Out 2.0 by TCSC**
