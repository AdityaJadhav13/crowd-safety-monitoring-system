# Crowd Safety Monitoring System - Architecture

## Overview

This system performs **crowd-level** safety monitoring using computer vision.
It is designed with privacy-by-design principles: **NO individual tracking, 
NO face detection, NO biometric analysis**.

## Directory Structure

```
/
├── main.py                 # Main entry point
├── config.py               # System configuration
├── utils.py                # Utility classes (VideoReader, FramePreprocessor, etc.)
├── requirements.txt        # Python dependencies
├── README.md               # User documentation
├── ARCHITECTURE.md         # This file
│
├── core/                   # Core processing modules
│   ├── __init__.py
│   ├── optical_flow.py     # Dense optical flow computation
│   ├── crowd_motion.py     # Crowd-level motion aggregation
│   ├── crowd_density.py    # Crowd density estimation
│   └── anomaly_detection.py# Temporal anomaly detection
│
├── addons/                 # Enhancement modules (ADD-ONs 1-9)
│   ├── __init__.py
│   ├── motion_texture.py       # ADD-ON 1: Spatial disorder detection
│   ├── direction_dominance.py  # ADD-ON 2: Flow direction analysis
│   ├── sustained_condition.py  # ADD-ON 3: Temporal persistence
│   ├── multi_metric_agreement.py # ADD-ON 4: Cross-metric validation
│   ├── historical_percentile.py  # ADD-ON 5: Adaptive thresholds
│   ├── zonal_risk.py           # ADD-ON 6: Spatial zone tracking
│   ├── sudden_reversal.py      # ADD-ON 7: Direction reversal detection
│   ├── rolling_baseline.py     # ADD-ON 8: Adaptive baseline
│   └── performance_metrics.py  # ADD-ON 9: System performance tracking
│
├── tests/                  # Unit and integration tests
│   ├── __init__.py
│   └── test_*.py
│
├── docs/                   # Documentation
│   └── addons/             # ADD-ON documentation
│
├── videos/                 # Demo video files
│   └── README.md
│
└── outputs/                # Runtime outputs (gitignored)
    └── .gitkeep
```

## Processing Pipeline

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
         ├──────────────────────────────┐
         ▼                              ▼
┌─────────────────┐            ┌─────────────────┐
│ CrowdMotion     │            │ CrowdDensity    │
│ Analyzer        │            │ Estimator       │
│ (+ ADD-ON 1,2)  │            │ (MOG2)          │
└────────┬────────┘            └────────┬────────┘
         │                              │
         └──────────────┬───────────────┘
                        │
                        ▼
              ┌─────────────────┐
              │ Temporal        │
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
              │ AlertLogger     │  Log & JSON output
              └─────────────────┘
```

## Ethics & Privacy Guarantees

### What This System Does NOT Do:
- ❌ Face detection or recognition
- ❌ Person identification or tracking
- ❌ Biometric analysis
- ❌ Individual behavior profiling
- ❌ Raw frame storage

### What This System DOES:
- ✅ Aggregate crowd statistics only
- ✅ Pixel-level optical flow (not person-level)
- ✅ Deterministic, explainable rules
- ✅ Full audit trail via logging
- ✅ Privacy-preserving density estimation

## Module Dependencies

```
main.py
  └── imports: utils.py, core/*, (optional: addons/*)

core/optical_flow.py
  └── imports: cv2, numpy (no internal deps)

core/crowd_motion.py
  └── imports: numpy, addons/motion_texture, addons/direction_dominance

core/crowd_density.py
  └── imports: cv2, numpy (no internal deps)

core/anomaly_detection.py
  └── imports: numpy, core/crowd_motion, core/crowd_density
               addons/sustained_condition, addons/multi_metric_agreement
               addons/historical_percentile, addons/zonal_risk
               addons/sudden_reversal, addons/rolling_baseline

addons/*
  └── imports: numpy only (standalone modules)
```

## ADD-ON Architecture

Each ADD-ON is:
1. **Optional**: Core system works without any ADD-ONs
2. **Standalone**: No cross-ADD-ON dependencies
3. **Configurable**: Enabled/disabled via config.py
4. **Explainable**: Deterministic algorithms only

| ADD-ON | Module | Purpose |
|--------|--------|---------|
| 1 | motion_texture.py | Spatial disorder detection |
| 2 | direction_dominance.py | Flow direction analysis |
| 3 | sustained_condition.py | Temporal persistence tracking |
| 4 | multi_metric_agreement.py | Cross-metric validation |
| 5 | historical_percentile.py | Adaptive thresholds |
| 6 | zonal_risk.py | Spatial zone risk mapping |
| 7 | sudden_reversal.py | Direction reversal detection |
| 8 | rolling_baseline.py | Adaptive baseline updates |
| 9 | performance_metrics.py | System performance tracking |

## Configuration

All parameters are centralized in `config.py`:
- Video processing settings
- Anomaly detection thresholds
- ADD-ON enable/disable flags
- Output verbosity settings
- Ethics compliance settings (all disabled by default)

## Testing

Run tests with:
```bash
pytest tests/ -v
```

Tests verify:
- Module imports resolve correctly
- Core pipeline processes without errors
- ADD-ONs integrate without breaking core
- Alert format matches specification
- No privacy violations in outputs
